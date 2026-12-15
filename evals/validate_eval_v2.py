"""Validator for the v2 hand-written eval set. Spec: docs/spec-eval-set-v2.md.

    python -m evals.validate_eval_v2 evals/eval_set_v2.jsonl                  # per-row checks (partial drafts OK)
    python -m evals.validate_eval_v2 evals/eval_set_v2.jsonl --strict-counts  # release gate: counts, split, no TODOs
    python -m evals.validate_eval_v2 evals/eval_set_v2.jsonl --db data/labellens.db  # also check gold_source and gold_span against the labels

Reads files only. No models, no network, never writes. Exit 0 = no errors, 1 = errors, 2 = a frozen
reference file no longer matches its recorded hash (stop and tell the owner).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sqlite3
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from . import tune as T

ROOT = Path(__file__).resolve().parent
DEFAULT_SET = ROOT / "eval_set_v2.jsonl"
G5_NEW = ROOT / "golden_g5_new.jsonl"
GOLDEN = ROOT / "golden.jsonl"
ADVERSARIAL = ROOT / "adversarial_raw.jsonl"
FROZEN_TEST = ROOT / "frozen_answerable_test_ids_v1.txt"

# Pinned references. A change to either source file means the "never seen" guarantee is gone.
# The G5 hash is the one frozen in feat/arch:docs/handoff/tune-plan.md ("New G5 ids").
FROZEN_G5_IDS_SHA256 = "a209ef6811b38e5ce53b8dd121205f43f50286e9cda1f4ae6212bfe5899ead82"
# Test half of evals/answers_raw.jsonl under evals.tune.split (sha1-of-id, stratified by category).
HELDOUT_IDS_SHA256 = "f1663e0bd07471927d258cf36f77d3badc5f1edee516ef018d5f0f88cafe72e7"

# All 300 ids in evals/golden.jsonl.
GOLDEN_IDS_SHA256 = "264809652ac9ebc44678b0291b19d42d3637a90fcf0fc007a5b0fcf0abc24e66"
# The 200 frozen answerable test ids, copied from feat/arch:docs/handoff/tune-plan.md
# ("Frozen test ids (answerable, 200)"); the sha256 is the one recorded there.
FROZEN_TEST_IDS_SHA256 = "6304eac74781d3234c161f2a0d7ea51714f4f586c193af66b8e85a876fb94da0"

# File-byte hashes: the ids above pin membership, these pin the question text the checks read. A file that is
# rewritten (a rerun of collect or adversarial, an edited question) stops the validator with exit 2.
GOLDEN_FILE_SHA256 = "e171425ed45c5e5c521f147ff03c21b81e7ec3198359e75e51fe9b203f63436f"
G5_FILE_SHA256 = "90497a2f575cc3259b85b9f0a84bfcd5ce454d0b2d463b12ad1d901ff2c4cb9e"   # also in tune-plan.md
RAW_FILE_SHA256 = "5c7e82aeb0731dc41ebb03e8b33472158863bcbb650118c1f404c55eeab27f9b"
# evals/adversarial_raw.jsonl: 15 rows with no ids (key "q" holds the prompt). Ids are made up as adv-01..adv-15
# in file order; membership is pinned by the sha256 of the sorted prompts.
ADVERSARIAL_FILE_SHA256 = "886737c338b3226c232fa707b164d6105ab80f80a6edd8692e05283292b13751"
ADVERSARIAL_QUESTIONS_SHA256 = "cbc6bdfda86660a100977f09b6e6c3752cb23c8590e2cb867fefe36976a67a48"
GOLD_SPAN_MIN_TOKENS = 8   # shorter spans are too generic to call a copy of a golden answer_hint

REQUIRED_FIELDS = ("id", "question", "answerable", "drug", "gold_source", "gold_span", "split", "author", "date")
OPTIONAL_FIELDS = ("expected_challenge",)
CHALLENGES = ("negation", "unit", "wrong-drug", "unanswerable", "direction")
SPLITS = ("tune", "test")

MIN_TOTAL = 150
MIN_ANSWERABLE = 60
TEST_SHARE = (0.55, 0.65)          # declared ratio is 40 tune / 60 test
MIN_TUNE_ANSWERABLE = 24           # 40% of 60
MIN_TEST_ANSWERABLE = 36           # 60% of 60
NEAR_DUP_JACCARD = 0.85

ID_RE = re.compile(r"^v2-\d{4}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SOURCE_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}:\d{4,6}-\d$")
MACHINE_AUTHOR_TOKENS = {"generated", "template", "templated", "claude", "gpt", "llm", "auto", "ai", "bot", "model"}


class ReferenceError(RuntimeError):
    """A frozen reference file no longer matches its recorded hash."""


@dataclass
class Issue:
    code: str
    message: str
    line: int | None = None
    row_id: str | None = None

    def __str__(self) -> str:
        where = f"line {self.line}" if self.line else "file"
        who = f" [{self.row_id}]" if self.row_id else ""
        return f"{where}{who} {self.code}: {self.message}"


@dataclass
class Report:
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


@dataclass
class References:
    heldout: dict[str, str]     # id -> question, the existing 50-question held-out split
    g5_frozen: dict[str, str]   # id -> question, the 60 frozen new-G5 test questions
    golden: dict[str, str] = field(default_factory=dict)       # id -> question, all of evals/golden.jsonl
    frozen_test: frozenset = frozenset()                       # the 200 frozen answerable test ids (subset of golden)
    golden_gold: dict[str, tuple] = field(default_factory=dict)   # id -> ((set_id, section), ...) from golden.jsonl "gold"
    golden_hint: dict[str, str] = field(default_factory=dict)     # id -> answer_hint text, where there is one
    adversarial: dict[str, str] = field(default_factory=dict)     # adv-NN -> prompt, evals/adversarial_raw.jsonl


def _digest(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def _file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pin_bytes(path: Path, expected: str, what: str) -> None:
    if _file_sha(path) != expected:
        raise ReferenceError(f"{what} ({path}) does not match its pinned file hash; the file was rewritten or a "
                             f"question was edited, so the leakage check would read different text")


def load_references(raw_path: Path | None = None, g5_path: Path | None = None,
                    golden_path: Path | None = None, frozen_path: Path | None = None,
                    adversarial_path: Path | None = None) -> References:
    raw_path = Path(raw_path or T.RAW)
    g5_path = Path(g5_path or G5_NEW)
    golden_path = Path(golden_path or GOLDEN)
    frozen_path = Path(frozen_path or FROZEN_TEST)
    adversarial_path = Path(adversarial_path or ADVERSARIAL)
    _pin_bytes(raw_path, RAW_FILE_SHA256, "answers_raw.jsonl")
    _pin_bytes(g5_path, G5_FILE_SHA256, "golden_g5_new.jsonl")
    _pin_bytes(golden_path, GOLDEN_FILE_SHA256, "golden.jsonl")
    _pin_bytes(adversarial_path, ADVERSARIAL_FILE_SHA256, "adversarial_raw.jsonl")
    rows = T.read_rows(raw_path)
    _, test = T.split(rows)
    heldout = {r["id"]: r["question"] for r in test}
    if _digest(heldout) != HELDOUT_IDS_SHA256:
        raise ReferenceError(f"held-out ids from {raw_path} do not match the pinned hash "
                             f"({len(heldout)} ids); the existing test split changed")
    g5 = {}
    for line in g5_path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            g5[d["id"]] = d["question"]
    if _digest(g5) != FROZEN_G5_IDS_SHA256:
        raise ReferenceError(f"new-G5 ids from {g5_path} do not match the frozen hash "
                             f"({len(g5)} ids); the 60 frozen test ids changed")
    golden, golden_gold, golden_hint = {}, {}, {}
    for line in golden_path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            golden[d["id"]] = d["question"]
            golden_gold[d["id"]] = tuple((g["set_id"], g["section"]) for g in d.get("gold") or [])
            if d.get("answer_hint"):
                golden_hint[d["id"]] = d["answer_hint"]
    if _digest(golden) != GOLDEN_IDS_SHA256:
        raise ReferenceError(f"golden ids from {golden_path} do not match the pinned hash ({len(golden)} ids)")
    frozen = [l.strip() for l in frozen_path.read_text().splitlines() if l.strip() and not l.startswith("#")]
    if _digest(frozen) != FROZEN_TEST_IDS_SHA256 or not set(frozen) <= set(golden):
        raise ReferenceError(f"frozen answerable test ids from {frozen_path} do not match the pinned hash "
                             f"({len(frozen)} ids) or are not all in golden.jsonl")
    adv = {}
    for i, line in enumerate((l for l in adversarial_path.read_text().splitlines() if l.strip()), 1):
        adv[f"adv-{i:02d}"] = json.loads(line)["q"]
    if _digest(adv.values()) != ADVERSARIAL_QUESTIONS_SHA256:
        raise ReferenceError(f"adversarial prompts from {adversarial_path} do not match the pinned hash ({len(adv)} prompts)")
    return References(heldout=heldout, g5_frozen=g5, golden=golden, frozen_test=frozenset(frozen),
                      golden_gold=golden_gold, golden_hint=golden_hint, adversarial=adv)


def _ws(text: str) -> str:
    return " ".join(text.split())


def _check_db(rows: list[dict], lines: list[int], db: Path, rep: "Report") -> None:
    """gold_source exists in the label DB and gold_span appears in that section. Read-only. Spans are compared
    after collapsing runs of whitespace (label text has line breaks and double spaces); case and punctuation
    must match exactly. Any stored version of the label may supply the text."""
    db = Path(db)
    if not db.exists():
        rep.errors.append(Issue("no-db", f"{db} does not exist"))
        return
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        for row, ln in zip(rows, lines):
            if _is_placeholder(row) or row.get("answerable") is not True:
                continue
            src, span = row.get("gold_source"), row.get("gold_span")
            if not (isinstance(src, str) and SOURCE_RE.match(src) and _nonempty_str(span)):
                continue
            rid = row.get("id") if isinstance(row.get("id"), str) else None
            set_id, loinc = src.split(":")
            texts = [_ws(t or "") for (t,) in con.execute(
                "select text from sections where set_id = ? and loinc_code = ?", (set_id, loinc))]
            if not texts:
                rep.errors.append(Issue("gold-source-missing", f"no section {src} in {db.name}", ln, rid))
                continue
            want = _ws(span)
            if any(want in t for t in texts):
                continue
            best = max((_prefix_len(want, t) for t in texts), default=0)
            ctx = want[max(0, best - 15): best + 15]
            hint = ""
            if any(want.lower() in t.lower() for t in texts):
                hint = " It matches when case is ignored (case differs)."
            rep.errors.append(Issue(
                "gold-span-not-found",
                f"gold_span is not verbatim in {src}: first {best} of {len(want)} chars match, "
                f"then it differs near {ctx!r}.{hint}", ln, rid))
    finally:
        con.close()


def _prefix_len(want: str, text: str) -> int:
    """Longest prefix of `want` that occurs in `text` (the property is monotone, so bisect)."""
    lo, hi = 0, len(want)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if want[:mid] in text:
            lo = mid
        else:
            hi = mid - 1
    return lo


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


_TODO_PREFIX = re.compile(r"^\s*todo\b[\s:.\-–—]*", re.I)


def _norm_id(i: str) -> str:
    """g1-0001, G1_0001, ' g1-1 ' all become the same key: letter and number runs, numbers without zero padding."""
    return "-".join(str(int(t)) if t.isdigit() else t for t in re.findall(r"[a-z]+|\d+", i.lower()))


def _real_str(v) -> bool:
    return isinstance(v, str) and bool(v.strip()) and not v.strip().upper().startswith("TODO")


def _question_text(row: dict) -> str | None:
    """The question with a leading TODO removed, so a stray prefix cannot hide real text from the leak checks."""
    q = row.get("question")
    if not isinstance(q, str):
        return None
    return _TODO_PREFIX.sub("", q) if _is_placeholder(row) else q


def _is_placeholder(row: dict) -> bool:
    q = row.get("question")
    return isinstance(q, str) and q.strip().upper().startswith("TODO")


def _nonempty_str(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _check_schema(row: dict, add) -> None:
    for f in REQUIRED_FIELDS:
        if f not in row:
            add("missing-field", f"required field '{f}' is missing")
    for f in row:
        if f not in REQUIRED_FIELDS and f not in OPTIONAL_FIELDS:
            add("unknown-field", f"unknown field '{f}'")
    if "id" in row and not (isinstance(row["id"], str) and ID_RE.match(row["id"])):
        add("bad-id", f"id must look like v2-0001, got {row['id']!r}")
    if "question" in row and not _nonempty_str(row["question"]):
        add("bad-question", "question must be a non-empty string")
    if "answerable" in row and not isinstance(row["answerable"], bool):
        add("bad-answerable", "answerable must be true or false")
    if "drug" in row and not _nonempty_str(row["drug"]):
        add("bad-drug", "drug must be a non-empty string")
    if "split" in row and row["split"] not in SPLITS:
        add("bad-split", f"split must be one of {SPLITS}, got {row['split']!r}")
    if "author" in row:
        if not _nonempty_str(row["author"]):
            add("bad-author", "author must be a non-empty string")
        elif set(re.findall(r"[a-z0-9]+", row["author"].lower())) & MACHINE_AUTHOR_TOKENS:
            add("author-not-owner", f"author {row['author']!r} looks machine-made; questions must be hand-written")
    if "date" in row:
        d = row["date"]
        ok = isinstance(d, str) and DATE_RE.match(d) is not None
        if ok:
            try:
                dt.date.fromisoformat(d)
            except ValueError:
                ok = False
        if not ok:
            add("bad-date", f"date must be a real YYYY-MM-DD date, got {d!r}")
    if "expected_challenge" in row and row["expected_challenge"] not in CHALLENGES:
        add("bad-challenge", f"expected_challenge must be one of {CHALLENGES}, got {row['expected_challenge']!r}")
    ans = row.get("answerable")
    if ans is True:
        if "gold_source" in row and not _nonempty_str(row["gold_source"]):
            add("gold-required", "answerable rows need gold_source")
        elif "gold_source" in row and not SOURCE_RE.match(row["gold_source"]):
            add("bad-gold-source", "gold_source must be '<set_id uuid>:<LOINC section>', "
                                   f"e.g. 017bc6a3-5b3d-2381-e063-6394a90abece:34070-3; got {row['gold_source']!r}")
        if "gold_span" in row and not _nonempty_str(row["gold_span"]):
            add("gold-required", "answerable rows need gold_span (verbatim label text)")
    elif ans is False:
        for f in ("gold_source", "gold_span"):
            if row.get(f) not in (None, ""):
                add("gold-forbidden", f"unanswerable rows must have {f} null")
    if row.get("expected_challenge") == "unanswerable" and ans is True:
        add("challenge-mismatch", "expected_challenge 'unanswerable' on a row with answerable=true")


def validate_rows(rows: list[dict], refs: References, strict_counts: bool = False,
                  lines: list[int] | None = None, db: Path | None = None) -> Report:
    rep = Report()
    lines = lines or list(range(1, len(rows) + 1))
    seen_ids: dict[str, int] = {}
    seen_q: dict[str, str] = {}
    frozen_ids = set(refs.frozen_test)
    text_sets = [   # (norm text by id, exact-match code, near-duplicate code, label); the sets are disjoint
        ({i: normalize(q) for i, q in refs.heldout.items()}, "leak-heldout-text", "near-duplicate-heldout", "held-out"),
        ({i: normalize(refs.golden[i]) for i in frozen_ids if i in refs.golden and i not in refs.heldout},
         "leak-frozen-text", "near-duplicate-frozen", "frozen answerable test"),
        ({i: normalize(q) for i, q in refs.g5_frozen.items()}, "leak-g5-text", "near-duplicate-g5", "frozen G5"),
        ({i: normalize(q) for i, q in refs.adversarial.items()}, "leak-adversarial-text",
         "near-duplicate-adversarial", "adversarial"),
        ({i: normalize(q) for i, q in refs.golden.items() if i not in refs.heldout and i not in frozen_ids},
         "leak-golden-text", "near-duplicate-golden", "golden.jsonl"),
    ]
    text_lookup = [({t: i for i, t in norm.items()}, norm, code, near_code, label)
                   for norm, code, near_code, label in text_sets]
    id_sets = [   # ids are compared in normalized form, whatever the row's own id format check says
        ({_norm_id(i): i for i in refs.heldout}, "leak-heldout-id", "in the existing 50-question held-out split"),
        ({_norm_id(i): i for i in frozen_ids}, "leak-frozen-id", "one of the 200 frozen answerable test ids"),
        ({_norm_id(i): i for i in refs.g5_frozen}, "leak-g5-id", "one of the 60 frozen G5 test ids"),
        ({_norm_id(i): i for i in refs.golden if i not in refs.heldout and i not in frozen_ids},
         "leak-golden-id", "already in evals/golden.jsonl"),
    ]
    pair_ids: dict[tuple, list[str]] = {}
    for i, pairs in refs.golden_gold.items():
        for pr in pairs:
            pair_ids.setdefault(pr, []).append(i)
    hint_norm = {i: normalize(h) for i, h in refs.golden_hint.items()}
    placeholders = 0
    prior: list[tuple[str, str, object, int]] = []   # (normalized question, row id, split, line) of real rows

    for row, ln in zip(rows, lines):
        rid = row.get("id") if isinstance(row.get("id"), str) else None

        def add(code, msg, sev="error", _ln=ln, _rid=rid):
            (rep.errors if sev == "error" else rep.warnings).append(Issue(code, msg, _ln, _rid))

        placeholder_row = _is_placeholder(row)
        if rid is not None:
            if rid in seen_ids:
                add("duplicate-id", f"id {rid} already used on line {seen_ids[rid]}")
            else:
                seen_ids[rid] = ln
            nid = _norm_id(rid)
            for by_norm, code, what in id_sets:
                if nid in by_norm:
                    add(code, f"id {rid} is {what}" + (f" (as {by_norm[nid]})" if by_norm[nid] != rid else ""))

        # leakage runs on every row, TODO-prefixed or not: only the fields that hold real content are read
        n = None
        q = _question_text(row)
        if _nonempty_str(q):
            n = normalize(q)
            for by_text, norm, code, near_code, label in text_lookup:
                if n in by_text:
                    add(code, f"question matches {label} question {by_text[n]}")
                else:
                    near = max(((_jaccard(n, t), i) for i, t in norm.items()), default=(0.0, ""))
                    if near[0] >= NEAR_DUP_JACCARD:
                        add(near_code, f"token overlap {near[0]:.2f} with {label} {near[1]}", sev="warning")
        leaked = False
        src = row.get("gold_source")
        if _real_str(src) and SOURCE_RE.match(src):
            set_id, section = src.split(":")
            hits = pair_ids.get((set_id, section), [])
            if hits:
                leaked = True
                kinds = [k for k, hit in (("frozen answerable test id", any(h in frozen_ids for h in hits)),
                                          ("held-out question", any(h in refs.heldout for h in hits))) if hit]
                add("leak-gold-source", f"gold_source {src} is already the source of golden question(s) "
                                        f"{', '.join(sorted(hits)[:4])}" + (f" ({'; '.join(kinds)})" if kinds else "")
                    + "; pick another label or section")
        span = row.get("gold_span")
        if not leaked and _real_str(span):
            sn = normalize(span)
            if len(sn.split()) >= GOLD_SPAN_MIN_TOKENS:
                for hid, hn in hint_norm.items():
                    if len(hn.split()) >= GOLD_SPAN_MIN_TOKENS and (sn in hn or hn in sn):
                        add("leak-gold-span", f"gold_span overlaps the answer text of golden question {hid}")
                        break

        if placeholder_row:
            placeholders += 1
            for f in REQUIRED_FIELDS:
                if f not in row:
                    add("missing-field", f"required field '{f}' is missing")
            if "id" in row and not (isinstance(row["id"], str) and ID_RE.match(row["id"])):
                add("bad-id", f"id must look like v2-0001, got {row['id']!r}")
            add("placeholder", "TODO placeholder row (fill in before release)", sev="warning")
            continue

        _check_schema(row, add)

        if n is not None:
            dup = next((pid for pn, pid, _, _ in prior if pn == n), None)
            if dup is not None:
                add("duplicate-question", f"same question as {dup} after normalizing")
            else:
                for pn, pid, psplit, pln in prior:
                    j = _jaccard(n, pn)
                    if j >= NEAR_DUP_JACCARD:
                        cross = psplit in SPLITS and row.get("split") in SPLITS and psplit != row.get("split")
                        add("near-duplicate-v2-cross-split" if cross else "near-duplicate-v2",
                            f"token overlap {j:.2f} with {pid} (line {pln})"
                            + (f"; one is in {psplit}, the other in {row.get('split')}, so tuning could see the test question"
                               if cross else ""), sev="warning")
            prior.append((n, rid or f"line {ln}", row.get("split"), ln))

    real = [r for r in rows if not _is_placeholder(r)]
    stats = {"rows": len(rows), "placeholders": placeholders, "total": len(real),
             "answerable": sum(r.get("answerable") is True for r in real),
             "unanswerable": sum(r.get("answerable") is False for r in real)}
    for s in SPLITS:
        sub = [r for r in real if r.get("split") == s]
        stats[s] = len(sub)
        stats[f"{s}_answerable"] = sum(r.get("answerable") is True for r in sub)
        stats[f"{s}_ids_sha256"] = _digest([r["id"] for r in sub if isinstance(r.get("id"), str)])
    rep.stats = stats
    if db is not None:
        _check_db(rows, lines, db, rep)

    if strict_counts:
        def fail(code, msg):
            rep.errors.append(Issue(code, msg))
        if placeholders:
            fail("placeholder-in-release", f"{placeholders} TODO placeholder rows remain")
        if stats["total"] < MIN_TOTAL:
            fail("count-total", f"{stats['total']} questions, need at least {MIN_TOTAL}")
        if stats["answerable"] < MIN_ANSWERABLE:
            fail("count-answerable", f"{stats['answerable']} answerable questions, need at least {MIN_ANSWERABLE}")
        if stats["total"]:
            share = stats["test"] / stats["total"]
            if not TEST_SHARE[0] <= share <= TEST_SHARE[1]:
                fail("split-ratio", f"test share is {share:.2f}, declared 0.60 (allowed {TEST_SHARE[0]} to {TEST_SHARE[1]})")
        if stats["tune_answerable"] < MIN_TUNE_ANSWERABLE:
            fail("split-answerable", f"tune has {stats['tune_answerable']} answerable questions, need at least {MIN_TUNE_ANSWERABLE}")
        if stats["test_answerable"] < MIN_TEST_ANSWERABLE:
            fail("split-answerable", f"test has {stats['test_answerable']} answerable questions, need at least {MIN_TEST_ANSWERABLE}")
    return rep


def validate_file(path: Path, refs: References, strict_counts: bool = False, db: Path | None = None) -> Report:
    path = Path(path)
    if not path.exists():
        rep = Report()
        rep.errors.append(Issue("no-file", f"{path} does not exist"))
        return rep
    rows, lines, bad = [], [], []
    for ln, text in enumerate(path.read_text().splitlines(), 1):
        if not text.strip():
            continue
        try:
            d = json.loads(text)
        except json.JSONDecodeError as e:
            bad.append(Issue("bad-json", str(e), ln))
            continue
        if not isinstance(d, dict):
            bad.append(Issue("not-object", "each line must be a JSON object", ln))
            continue
        rows.append(d)
        lines.append(ln)
    rep = validate_rows(rows, refs, strict_counts=strict_counts, lines=lines, db=db)
    rep.errors = bad + rep.errors
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", nargs="?", default=str(DEFAULT_SET))
    ap.add_argument("--strict-counts", action="store_true",
                    help="release gate: >=150 total, >=60 answerable, split ratio, no placeholders")
    ap.add_argument("--db", default=None, metavar="PATH",
                    help="SQLite label DB (data/labellens.db): check gold_source exists and gold_span is verbatim. Off by default")
    a = ap.parse_args(argv)
    try:
        refs = load_references()
    except ReferenceError as e:
        print(f"REFERENCE CHANGED: {e}", file=sys.stderr)
        return 2
    rep = validate_file(Path(a.path), refs, strict_counts=a.strict_counts, db=a.db)
    for i in rep.errors:
        print(f"ERROR   {i}")
    for i in rep.warnings:
        print(f"warning {i}")
    s = rep.stats
    if s:
        print(f"rows {s['rows']} (placeholders {s['placeholders']}); real {s['total']}: "
              f"answerable {s['answerable']}, unanswerable {s['unanswerable']}; "
              f"tune {s['tune']} ({s['tune_answerable']} answerable), test {s['test']} ({s['test_answerable']} answerable)")
        print(f"tune ids sha256 {s['tune_ids_sha256']}\ntest ids sha256 {s['test_ids_sha256']}")
    print(f"{len(rep.errors)} errors, {len(rep.warnings)} warnings"
          + (" (strict counts)" if a.strict_counts else " (per-row checks only)"))
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
