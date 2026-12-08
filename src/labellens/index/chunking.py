"""Section-aware chunking (spec 4.2).

One chunk per subsection (split on numbered headings like "2.2 Renal impairment"),
then windowed to <= max_tokens with `overlap` tokens of overlap. Tables become their
own chunks: markdown text for embedding + raw rows for exact answers.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field

MAX_TOKENS = 512
OVERLAP = 64

# "2.2 Renal Impairment" / "5.10 Hypoglycemia" style subsection headings inside section text.
_SUBSEC_RE = re.compile(r"(?:(?<=\s)|^)(\d{1,2}\.\d{1,2})\s+(?=[A-Z])")
_TOKEN_RE = re.compile(r"\S+")


@dataclass
class Chunk:
    chunk_id: str
    set_id: str
    version: str
    effective_time: str | None
    section: str  # LOINC code
    section_title: str | None
    subsection: str | None
    drug_names: list[str]
    text: str
    kind: str = "text"  # "text" | "table"
    section_id: str | None = None
    rows: list[list[str]] | None = None
    table_id: str | None = None
    score: float = 0.0
    scores: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def payload(self) -> dict:
        d = self.to_dict()
        d.pop("score"), d.pop("scores")
        d["drug_names_lc"] = [n.lower() for n in self.drug_names]
        return d


def count_tokens(text: str) -> int:
    # Whitespace tokens slightly undercount WordPiece; we use 0.75 * budget as a safe proxy.
    return len(_TOKEN_RE.findall(text))


def split_subsections(text: str) -> list[tuple[str | None, str]]:
    """Split section text at numbered subsection headings. Returns [(subsection_no, text)]."""
    text = (text or "").strip()
    if not text:
        return []
    idx = [m.start(1) for m in _SUBSEC_RE.finditer(text)]
    if not idx:
        return [(None, text)]
    parts: list[tuple[str | None, str]] = []
    if idx[0] > 0 and text[: idx[0]].strip():
        parts.append((None, text[: idx[0]].strip()))
    for i, start in enumerate(idx):
        end = idx[i + 1] if i + 1 < len(idx) else len(text)
        seg = text[start:end].strip()
        no = seg.split(None, 1)[0]
        if parts and parts[-1][0] == no:  # repeated number (cross-reference) -> merge
            parts[-1] = (no, parts[-1][1] + " " + seg)
        else:
            parts.append((no, seg))
    return parts


def window(text: str, max_tokens: int = MAX_TOKENS, overlap: int = OVERLAP) -> list[str]:
    budget = max(16, int(max_tokens * 0.75))  # headroom for subword tokenization
    toks = _TOKEN_RE.findall(text)
    if len(toks) <= budget:
        return [text] if toks else []
    step = max(1, budget - overlap)
    out = []
    for start in range(0, len(toks), step):
        out.append(" ".join(toks[start : start + budget]))
        if start + budget >= len(toks):
            break
    return out


def rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [[(c or "").replace("|", "/").strip() for c in r] + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(norm[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join(lines)


def table_windows(rows: list[list[str]], max_tokens: int = MAX_TOKENS) -> list[str]:
    """Split a table between rows, never inside one, and repeat the header row (and separator)
    in every piece so each chunk is a readable table (dose, population and unit stay together)."""
    if not rows:
        return []
    budget = max(16, int(max_tokens * 0.75))
    width = max(len(r) for r in rows)
    norm = [[(c or "").replace("|", "/").replace("\n", " ").strip() for c in r] + [""] * (width - len(r)) for r in rows]
    header = "| " + " | ".join(norm[0]) + " |\n|" + "---|" * width
    fmt = lambda r: "| " + " | ".join(r) + " |"
    used = count_tokens(header)
    pieces: list[list[str]] = [[]]
    for r in norm[1:]:
        line = fmt(r)
        cost = count_tokens(line)
        if pieces[-1] and used + cost > budget:
            pieces.append([])
            used = count_tokens(header)
        pieces[-1].append(line)
        used += cost
    return [header + ("\n" + "\n".join(p) if p else "") for p in pieces]


def _drug_names(brand: str | None, generic: str | None) -> list[str]:
    names = []
    for v in (brand, generic):
        for n in re.split(r"[,;/]| and ", v or ""):
            n = n.strip()
            if n and n.lower() not in {x.lower() for x in names}:
                names.append(n)
    return names


def chunks_from_db(db_path: str, max_tokens: int = MAX_TOKENS, overlap: int = OVERLAP) -> list[Chunk]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    labels = {
        (r["set_id"], r["version"]): r
        for r in con.execute("SELECT set_id, version, effective_time, brand, generic FROM labels")
    }
    has_tables = bool(con.execute("SELECT 1 FROM sqlite_master WHERE name='tables'").fetchone())
    tables: dict[str, list[sqlite3.Row]] = {}
    if has_tables:
        for t in con.execute("SELECT id, section_id, html, rows_json FROM tables ORDER BY id"):
            tables.setdefault(t["section_id"], []).append(t)

    out: list[Chunk] = []
    for s in con.execute("SELECT id, set_id, version, loinc_code, title, text FROM sections ORDER BY id"):
        lab = labels.get((s["set_id"], s["version"]))
        if lab is None:
            continue
        names = _drug_names(lab["brand"], lab["generic"])
        base = dict(
            set_id=s["set_id"], version=str(s["version"]), effective_time=lab["effective_time"],
            section=s["loinc_code"], section_title=s["title"], drug_names=names, section_id=s["id"],
        )
        prefix = f"{'/'.join(names)} - {s['title'] or s['loinc_code']}: "
        n = 0
        for sub, sub_text in split_subsections(s["text"]):
            ws = window(sub_text, max_tokens, overlap)
            head = " ".join(_TOKEN_RE.findall(sub_text)[:8]) if sub else ""   # "2.2 Renal Impairment ..."
            for k, w in enumerate(ws):
                # continuation windows lose the subsection heading; restate it so they stay attributable
                ctx = f"[{head} ...] " if k and head else ""
                out.append(Chunk(chunk_id=f"{s['id']}:c{n}", subsection=sub, text=prefix + ctx + w, **base))
                n += 1
        for i, t in enumerate(tables.get(s["id"], [])):
            try:
                rows = json.loads(t["rows_json"] or "[]")
            except json.JSONDecodeError:
                rows = []
            pieces = table_windows(rows, max_tokens)
            if not pieces:   # no parsed rows: fall back to the flattened html text
                md = re.sub(r"<[^>]+>", " ", t["html"] or "")
                pieces = window(md, max_tokens, overlap) or ([md] if md.strip() else [])
            for j, w in enumerate(pieces):
                out.append(Chunk(chunk_id=f"{t['id']}:c{j}", subsection=None, text=prefix + "\n" + w,
                                 kind="table", rows=rows, table_id=t["id"], **base))
    con.close()
    return out
