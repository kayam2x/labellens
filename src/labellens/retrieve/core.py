"""Hybrid retrieval (spec 4.3): filters -> BM25 + dense -> RRF -> cross-encoder rerank."""
from __future__ import annotations

import copy
import difflib
import os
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
# Cross-encoder cost is linear in pairs; only the RRF top-N are reranked (the rest keep RRF order
# below them). 20 pairs x 128 tokens (int8): p50 2.4 s / p95 3.0 s on 2 CPU cores (24: p50 2.8 s).
DRUG_BOOST = os.environ.get("LABELLENS_DRUG_BOOST", "1") != "0"
FANOUT_MAX_DRUGS = 6  # fan-out handles longer drug lists than the pooled boost
DRUG_BOOST_MAX = 4  # more named drugs than this = probably a dictionary false positive
# Cross-drug questions ("Which of A, B and C ...") get one filtered retrieval per named drug.
FANOUT = os.environ.get("LABELLENS_FANOUT", "1") != "0"
FANOUT_MIN_PER_DRUG = 2
FANOUT_SECTION = os.environ.get("LABELLENS_FANOUT_SECTION", "1") != "0"
RERANK_CANDIDATES = int(os.environ.get("LABELLENS_RERANK_CANDIDATES", "20"))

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
    # Full SPL section titles (G4 questions name sections this way).
    "indications and usage": ["34067-9"], "dosage and administration": ["34068-7"],
    "dosage forms and strengths": ["43678-2"], "how supplied": ["34069-5"],
    "storage and handling": ["44425-7", "34069-5"], "medication guide": ["42231-1"],
    "information for patients": ["34076-0"], "patient counseling": ["34076-0"],
    "patient package insert": ["42230-3"], "instructions for use": ["59845-8"],
    "description": ["34089-3"], "clinical studies": ["34092-7"],
    "use in specific populations": ["43684-0"], "pediatric use": ["34081-0"],
    "geriatric use": ["34082-8"], "nursing mothers": ["34080-2"], "lactation": ["77290-5"],
    "mechanism of action": ["43679-0"], "pharmacodynamics": ["43681-6"],
    "nonclinical toxicology": ["43680-8"], "drug abuse and dependence": ["42227-9"],
    "recent major changes": ["43683-2"],
}


@dataclass
class Filters:
    """All fields optional. Lists are OR-ed; fields are AND-ed.

    drug: brand/generic name(s), case-insensitive (substring match against chunk drug names).
    section: LOINC code(s) or alias names from SECTION_ALIASES.
    set_id: restrict to label set(s).
    version: exact version string (needs set_id or a single drug to be meaningful).
    as_of: YYYYMMDD; per set_id, use the newest version with effective_time <= as_of.
    versions: OR-list of exact version strings (e.g. ["7", "8"] for a G4 diff question).
    latest: default True; per set_id keep only the newest version. Ignored if version(s)/as_of set.
    n_latest: with latest, keep the newest N versions per set_id (2 = "current vs previous").
    kind: "text" | "table".
    """

    drug: list[str] | str | None = None
    section: list[str] | str | None = None
    set_id: list[str] | str | None = None
    version: str | None = None
    as_of: str | None = None
    latest: bool = True
    kind: str | None = None
    versions: list[str] | None = None
    n_latest: int = 1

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
    elif f.versions:
        vs = {str(v) for v in f.versions}
        m &= np.array([c.version in vs for c in ch])
    elif f.latest and f.n_latest > 1 and not f.as_of:
        per: dict[str, set[str]] = {}
        for c in ch:
            per.setdefault(c.set_id, set()).add(c.version)
        keep = {s: set(sorted(v, key=_vkey)[-f.n_latest:]) for s, v in per.items()}
        m &= np.array([c.version in keep[c.set_id] for c in ch])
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


def route_query(query: str, index: Index) -> tuple[Filters, dict | None]:
    """Filters chosen from the query text when the caller passed none.

    Only change/version questions are routed (everything else keeps the default latest-only
    search): drug filter + every relevant version (explicit "version 7 ... version 8", else the
    newest two per label) + section filter when a section is named. Returns (filters, change_info)
    where info["change"] says whether the query was routed (info also carries parsed drugs,
    sections and versions).
    """
    from .query import parse_query

    pq = parse_query(query, index)
    info = {"versions": pq.versions, "drugs": pq.drugs, "sections": pq.sections, "change": False}
    if not (pq.is_change and pq.drugs and not pq.is_comparison) and not (pq.drugs and len(pq.versions) >= 2):
        return Filters(), info
    f = Filters(drug=pq.drugs, section=pq.sections or None)
    if len(pq.versions) >= 2:
        f.versions, f.latest = pq.versions, False
    else:
        f.n_latest = 2
    m = build_mask(index, f)
    if m is not None and not m.any() and f.section:  # section alias missed -> drop it
        f.section = None
        m = build_mask(index, f)
    if m is not None and not m.any():
        return Filters(), info
    return f, {**info, "change": True}


def retrieve(query: str, filters: Filters | dict | None = None, k: int = TOP_K, *,
             mode: str = "hybrid_rerank", index: Index | None = None,
             candidates: int = CANDIDATES, rerank_candidates: int | None = None,
             auto_route: bool = True) -> list[Chunk]:
    """Return top-k chunks (copies) with `.score` (final) and `.scores` breakdown.

    mode: "bm25" | "dense" | "hybrid" | "hybrid_rerank" (default) - the eval baselines.
    scores keys: bm25, bm25_rank, dense, dense_rank, rrf, rerank (when computed).
    rerank_candidates: how many fused candidates the cross-encoder scores (default
        RERANK_CANDIDATES); the remainder follow in fused order.
    auto_route: with filters=None, change/version questions are routed by `route_query` to search
        all relevant versions, and the result is reordered so the top section appears in both
        versions as adjacent pairs (scores["pair"] = "old"|"new", scores["pair_with"] = chunk_id).
    """
    index = index or get_index()
    info = None
    if filters is None and auto_route:
        f, info = route_query(query, index)
    else:
        f = Filters.coerce(filters)
    change = info if info and info["change"] else None
    if (FANOUT and info and not change and 2 <= len(info["drugs"]) <= FANOUT_MAX_DRUGS
            and mode in ("bm25", "dense", "hybrid", "hybrid_rerank") and _cross_drug(query)):
        fan = _fanout(query, info["drugs"], info["sections"], k, mode=mode, index=index,
                      candidates=candidates, rerank_candidates=rerank_candidates)
        if fan:
            return fan
    mask = build_mask(index, f)
    sparse = index.bm25_search(query, mask, candidates) if mode != "dense" else []
    dense = index.dense_search(query, mask, candidates) if mode != "bm25" else []
    # Drug boost: when the query names drugs but no filter was given, add drug-filtered
    # result lists to the fusion so the named drug's chunks reach the (small) rerank pool.
    boost_s, boost_d = [], []
    if info and not change and info["drugs"] and len(info["drugs"]) <= DRUG_BOOST_MAX and DRUG_BOOST:
        bm = build_mask(index, Filters(drug=info["drugs"]))
        if bm is None or bm.any():
            boost_s = index.bm25_search(query, bm, candidates) if mode != "dense" else []
            boost_d = index.dense_search(query, bm, candidates) if mode != "bm25" else []
    if mode == "bm25":
        fused = rrf([sparse, boost_s])[:candidates] if boost_s else sparse
    elif mode == "dense":
        fused = rrf([dense, boost_d])[:candidates] if boost_d else dense
    else:
        fused = rrf([l for l in (sparse, dense, boost_s, boost_d) if l])[:candidates]
    sp = {i: (r, s) for r, (i, s) in enumerate(sparse)}
    dn = {i: (r, s) for r, (i, s) in enumerate(dense)}
    out: list[Chunk] = []
    for i, s in fused:
        out.append(_result(index, i, s, mode, sp, dn))
    if mode == "hybrid_rerank" and out:
        rr = get_reranker()
        if rr is not None:
            n = RERANK_CANDIDATES if rerank_candidates is None else rerank_candidates
            head, tail = out[:n], out[n:]
            for c, s in zip(head, rr.score(query, [c.text for c in head])):
                c.scores["rerank"] = s
                c.score = s
            head.sort(key=lambda c: -c.score)
            floor = min((c.score for c in head), default=0.0)
            for j, c in enumerate(tail):  # keep tail below the reranked head, in fused order
                c.score = floor - 1e-3 * (j + 1)
            out = head + tail
    if change is not None and out:
        out = _pair_versions(out, index, mask, f, mode, sp, dn, k)
    return out[:k]


def _cross_drug(query: str) -> bool:
    from .query import CROSS_DRUG_CUE
    return bool(CROSS_DRUG_CUE.search(query))


def _fanout(query: str, drugs: list[str], sections: list[str], k: int, **kw) -> list[Chunk]:
    """One filtered retrieval per named drug, merged round-robin in the order the drugs were found.

    k per drug = max(FANOUT_MIN_PER_DRUG, ceil(k / ndrugs)). A drug with no chunks is skipped;
    returns [] (caller falls back to the pooled search) when no drug yields anything. Each chunk
    carries scores["fanout_drug"] = the drug whose filtered search returned it.
    """
    per = max(FANOUT_MIN_PER_DRUG, -(-k // len(drugs)))
    groups: dict[str, list[Chunk]] = {}
    for d in drugs:
        res = []
        if sections and FANOUT_SECTION:  # the named section(s) first, then the drug's best other chunks
            res = retrieve(query, Filters(drug=d, section=sections), per, auto_route=False, **kw)
        if len(res) < per:
            have = {c.chunk_id for c in res}
            more = retrieve(query, Filters(drug=d), per + len(res), auto_route=False, **kw)
            res += [c for c in more if c.chunk_id not in have][: per - len(res)]
        for c in res:
            c.scores = {**c.scores, "fanout_drug": d}
        if res:
            groups[d] = res
    return merge_compare(groups)[:max(k, len(groups))] if groups else []


def _result(index: Index, i: int, s: float, mode: str, sp: dict, dn: dict) -> Chunk:
    c = copy.copy(index.chunks[i])
    c.scores = {"rrf" if mode.startswith("hybrid") else mode: s}
    if i in sp:
        c.scores.update(bm25=sp[i][1], bm25_rank=sp[i][0] + 1)
    if i in dn:
        c.scores.update(dense=dn[i][1], dense_rank=dn[i][0] + 1)
    c.score = s
    return c


def _pair_versions(out: list[Chunk], index: Index, mask, f: Filters, mode: str,
                   sp: dict, dn: dict, k: int, max_groups: int = 2) -> list[Chunk]:
    """Put (old, new) chunk pairs of the best-ranked (set_id, section) groups first.

    For each group, the two versions compared are the explicitly requested ones (when the query
    named them and both exist), else the two newest versions of that set_id inside the mask. A
    version missing from the ranked list is filled with its best-ranked chunk, or the first chunk
    of that section/version in the index.
    """
    vers_by_group: dict[tuple, set[str]] = {}
    allowed = range(len(index.chunks)) if mask is None else np.flatnonzero(mask)
    for i in allowed:
        c = index.chunks[i]
        vers_by_group.setdefault((c.set_id, c.section), set()).add(c.version)
    groups: list[tuple] = []
    for c in out:
        g = (c.set_id, c.section)
        if g not in groups and len(vers_by_group.get(g, ())) >= 2:
            groups.append(g)
        if len(groups) >= max_groups:
            break
    pinned: list[Chunk] = []
    used: set[str] = set()
    for g in groups:
        vs = sorted(vers_by_group[g], key=_vkey)
        want = [str(v) for v in (f.versions or []) if str(v) in vs]
        pair = sorted(want, key=_vkey)[-2:] if len(want) >= 2 else vs[-2:]
        picked = []
        for v in pair:
            best = next((c for c in out if (c.set_id, c.section) == g and c.version == v
                         and c.chunk_id not in used), None)
            if best is None:
                j = next(j for j in allowed if (index.chunks[j].set_id, index.chunks[j].section) == g
                         and index.chunks[j].version == v)
                best = _result(index, int(j), 0.0, mode, sp, dn)
                best.score = min((c.score for c in out), default=0.0)
            picked.append(best)
        old, new = picked
        old.scores = {**old.scores, "pair": "old", "pair_with": new.chunk_id}
        new.scores = {**new.scores, "pair": "new", "pair_with": old.chunk_id}
        if len(pinned) + 2 > max(k, 2):
            break
        pinned += [old, new]
        used |= {old.chunk_id, new.chunk_id}
    return pinned + [c for c in out if c.chunk_id not in used]


def version_pairs(chunks: list[Chunk]) -> list[dict]:
    """(old, new) pairs marked by a routed change query, ready for `diff_versions`:
    [{"set_id", "section", "old_version", "new_version", "old": Chunk, "new": Chunk}]."""
    by_id = {c.chunk_id: c for c in chunks}
    out = []
    for c in chunks:
        s = getattr(c, "scores", None) or {}
        if s.get("pair") == "old" and s.get("pair_with") in by_id:
            n = by_id[s["pair_with"]]
            out.append({"set_id": c.set_id, "section": c.section, "old_version": c.version,
                        "new_version": n.version, "old": c, "new": n})
    return out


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
