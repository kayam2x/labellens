"""Hybrid retrieval (spec 4.3): filters -> BM25 + dense -> RRF -> cross-encoder rerank."""
from __future__ import annotations

import copy
import difflib
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from labellens.index.chunking import Chunk
from labellens.index.models import get_reranker
from labellens.index.store import DEFAULT_INDEX_DIR, Index, load_index

RRF_K = 60
CANDIDATES = 50
TOP_K = 8

# Section intent -> LOINC codes. Old-format "Warnings" (34071-1) sits with W&P.
SECTION_ALIASES: dict[str, list[str]] = {
    "boxed warning": ["34066-1"], "black box": ["34066-1"],
    "indications": ["34067-9"], "indicated": ["34067-9"],
    "dosage": ["34068-7"], "dosing": ["34068-7"], "dose": ["34068-7"],
    "dosage forms": ["43678-2"], "contraindications": ["34070-3"], "contraindicated": ["34070-3"],
    "warnings and precautions": ["43685-7", "34071-1"], "precautions": ["43685-7", "42232-9", "34071-1"],
    "warnings": ["43685-7", "34071-1"], "adverse reactions": ["34084-4"], "side effects": ["34084-4"],
    "drug interactions": ["34073-7"], "interaction": ["34073-7"], "interactions": ["34073-7"],
    "pregnancy": ["42228-7"], "overdosage": ["34088-5"], "overdose": ["34088-5"],
    "clinical pharmacology": ["34090-1"], "pharmacokinetics": ["43682-4"],
}


@dataclass
class Filters:
    """All fields optional. Lists are OR-ed; fields are AND-ed.

    drug: brand/generic name(s), case-insensitive (substring match against chunk drug names).
    section: LOINC code(s) or alias names from SECTION_ALIASES.
    set_id: restrict to label set(s).
    version: exact version string (needs set_id or a single drug to be meaningful).
    as_of: YYYYMMDD; per set_id, use the newest version with effective_time <= as_of.
    latest: default True; per set_id keep only the newest version. Ignored if version/as_of set.
    kind: "text" | "table".
    """

    drug: list[str] | str | None = None
    section: list[str] | str | None = None
    set_id: list[str] | str | None = None
    version: str | None = None
    as_of: str | None = None
    latest: bool = True
    kind: str | None = None

    @classmethod
    def coerce(cls, f: "Filters | dict | None") -> "Filters":
        if f is None:
            return cls()
        if isinstance(f, cls):
            return f
        return cls(**{k: v for k, v in f.items() if k in cls.__dataclass_fields__})


def _as_list(v) -> list[str]:
    if v is None:
        return []
    return [v] if isinstance(v, str) else list(v)


def _vkey(v: str):
    return (0, int(v), "") if str(v).isdigit() else (1, 0, str(v))


def resolve_sections(names) -> list[str]:
    out: list[str] = []
    for s in _as_list(names):
        codes = SECTION_ALIASES.get(s.lower().strip(), [s])
        out += [c for c in codes if c not in out]
    return out


def build_mask(index: Index, f: Filters) -> np.ndarray | None:
    ch = index.chunks
    if not ch:
        return None
    m = np.ones(len(ch), dtype=bool)
    drugs = [d.lower() for d in _as_list(f.drug)]
    if drugs:
        m &= np.array([any(d in n.lower() or n.lower() in d for n in c.drug_names for d in drugs) for c in ch])
    secs = resolve_sections(f.section)
    if secs:
        m &= np.array([c.section in secs for c in ch])
    sids = _as_list(f.set_id)
    if sids:
        m &= np.array([c.set_id in sids for c in ch])
    if f.kind:
        m &= np.array([c.kind == f.kind for c in ch])
    if f.version is not None:
        m &= np.array([c.version == str(f.version) for c in ch])
    elif f.as_of or f.latest:
        # pick one version per set_id
        best: dict[str, str] = {}
        for c in ch:
            if f.as_of and (c.effective_time or "") > f.as_of:
                continue
            b = best.get(c.set_id)
            if b is None or _vkey(c.version) > _vkey(b):
                best[c.set_id] = c.version
        m &= np.array([best.get(c.set_id) == c.version for c in ch])
    return None if m.all() else m


def rrf(rank_lists: list[list[tuple[int, float]]], k: int = RRF_K) -> list[tuple[int, float]]:
    agg: dict[int, float] = {}
    for lst in rank_lists:
        for r, (i, _) in enumerate(lst):
            agg[i] = agg.get(i, 0.0) + 1.0 / (k + r + 1)
    return sorted(agg.items(), key=lambda x: -x[1])


@lru_cache(maxsize=4)
def get_index(index_dir: str = DEFAULT_INDEX_DIR) -> Index:
    return load_index(index_dir)


def retrieve(query: str, filters: Filters | dict | None = None, k: int = TOP_K, *,
             mode: str = "hybrid_rerank", index: Index | None = None,
             candidates: int = CANDIDATES) -> list[Chunk]:
    """Return top-k chunks (copies) with `.score` (final) and `.scores` breakdown.

    mode: "bm25" | "dense" | "hybrid" | "hybrid_rerank" (default) - the eval baselines.
    scores keys: bm25, bm25_rank, dense, dense_rank, rrf, rerank (when computed).
    """
    index = index or get_index()
    f = Filters.coerce(filters)
    mask = build_mask(index, f)
    sparse = index.bm25_search(query, mask, candidates) if mode != "dense" else []
    dense = index.dense_search(query, mask, candidates) if mode != "bm25" else []
    if mode == "bm25":
        fused = sparse
    elif mode == "dense":
        fused = dense
    else:
        fused = rrf([sparse, dense])[:candidates]
    sp = {i: (r, s) for r, (i, s) in enumerate(sparse)}
    dn = {i: (r, s) for r, (i, s) in enumerate(dense)}
    out: list[Chunk] = []
    for i, s in fused:
        c = copy.copy(index.chunks[i])
        c.scores = {"rrf" if mode.startswith("hybrid") else mode: s}
        if i in sp:
            c.scores.update(bm25=sp[i][1], bm25_rank=sp[i][0] + 1)
        if i in dn:
            c.scores.update(dense=dn[i][1], dense_rank=dn[i][0] + 1)
        c.score = s
        out.append(c)
    if mode == "hybrid_rerank" and out:
        rr = get_reranker()
        if rr is not None:
            for c, s in zip(out, rr.score(query, [c.text for c in out])):
                c.scores["rerank"] = s
                c.score = s
            out.sort(key=lambda c: -c.score)
    return out[:k]


def retrieve_compare(query: str, drugs: list[str], filters: Filters | dict | None = None,
                     k_per_drug: int = 3, **kw) -> dict[str, list[Chunk]]:
    """G3: one retrieval per drug (drug filter applied), returned grouped by drug."""
    base = Filters.coerce(filters)
    out = {}
    for d in drugs:
        f = copy.copy(base)
        f.drug = d
        out[d] = retrieve(query, f, k_per_drug, **kw)
    return out


def merge_compare(groups: dict[str, list[Chunk]]) -> list[Chunk]:
    """Interleave per-drug results round-robin so every drug is represented."""
    merged, seen = [], set()
    for r in range(max((len(v) for v in groups.values()), default=0)):
        for lst in groups.values():
            if r < len(lst) and lst[r].chunk_id not in seen:
                seen.add(lst[r].chunk_id)
                merged.append(lst[r])
    return merged


# ---------------- G4 diffs ----------------
@dataclass
class SectionDiff:
    set_id: str
    section: str
    section_title: str | None
    old_version: str | None
    new_version: str | None
    status: str  # "added" | "removed" | "changed" | "unchanged"
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unified: str = ""
    old_section_id: str | None = None
    new_section_id: str | None = None

    def to_dict(self):
        return self.__dict__.copy()


_SENT = re.compile(r"(?<=[.;:])\s+(?=[A-Z0-9])")


def list_versions(db_path: str, set_id: str) -> list[dict]:
    import sqlite3

    con = sqlite3.connect(db_path)
    rows = con.execute("SELECT version, effective_time FROM labels WHERE set_id=?", (set_id,)).fetchall()
    con.close()
    return sorted([{"version": v, "effective_time": e} for v, e in rows], key=lambda d: _vkey(d["version"]))


def diff_versions(db_path: str, set_id: str, old_version: str | None = None, new_version: str | None = None,
                  sections: list[str] | str | None = None, include_unchanged: bool = False) -> list[SectionDiff]:
    """Section-level sentence diff between two versions (defaults: previous vs latest)."""
    import sqlite3

    vers = [d["version"] for d in list_versions(db_path, set_id)]
    if not vers:
        return []
    new_version = new_version or vers[-1]
    if old_version is None:
        prior = [v for v in vers if _vkey(v) < _vkey(new_version)]
        old_version = prior[-1] if prior else None
    con = sqlite3.connect(db_path)

    def load(v):
        if v is None:
            return {}
        return {r[0]: r for r in con.execute(
            "SELECT loinc_code, id, title, text FROM sections WHERE set_id=? AND version=?", (set_id, v))}

    old, new = load(old_version), load(new_version)
    con.close()
    want = set(resolve_sections(sections)) if sections else None
    out = []
    for code in sorted(set(old) | set(new)):
        if want and code not in want:
            continue
        o, n = old.get(code), new.get(code)
        os_ = _SENT.split((o[3] if o else "") or "") if o else []
        ns_ = _SENT.split((n[3] if n else "") or "") if n else []
        os_ = [s.strip() for s in os_ if s.strip()]
        ns_ = [s.strip() for s in ns_ if s.strip()]
        status = "added" if not o else "removed" if not n else ("unchanged" if os_ == ns_ else "changed")
        if status == "unchanged" and not include_unchanged:
            continue
        sm = difflib.SequenceMatcher(a=os_, b=ns_, autojunk=False)
        added, removed = [], []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag in ("replace", "delete"):
                removed += os_[i1:i2]
            if tag in ("replace", "insert"):
                added += ns_[j1:j2]
        out.append(SectionDiff(
            set_id=set_id, section=code, section_title=(n or o)[2], old_version=old_version,
            new_version=new_version, status=status, added=added, removed=removed,
            unified="\n".join(difflib.unified_diff(os_, ns_, f"v{old_version}", f"v{new_version}", lineterm="")),
            old_section_id=o[1] if o else None, new_section_id=n[1] if n else None))
    return out
