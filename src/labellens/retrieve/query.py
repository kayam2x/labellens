"""Lightweight query parsing: drug names (normalized, see normalize.py) + section intent.

Drug names go through `DrugNormalizer` (RxNorm-lite, offline): brands, salt forms and aliases map to a
canonical ingredient. The dictionary comes from labels(brand, generic) in the index's DB, limited to the
indexed labels; without a DB it falls back to the chunk names. Spec: docs/spec-rxnorm-normalize.md.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from labellens.index.store import DEFAULT_DB, Index
from .core import SECTION_ALIASES
from .normalize import DrugMention, DrugNormalizer

_VERSION = re.compile(r"\b(?:versions?|v)\s*(\d{1,4})\b(?:\s*(?:and|to|vs\.?|,|-)\s*(?:version\s*|v\s*)?(\d{1,4})\b)?", re.I)
_YEAR = re.compile(r"\b(?:since|after|from|before|as of|in)\s+(19|20)(\d{2})\b", re.I)


# "Which of A, B and C ...": wording that asks about the drugs side by side. Two drug names alone
# are not enough ("does X's label warn about Y" names two drugs but asks about one label).
CROSS_DRUG_CUE = re.compile(r"\b(which|compare|comparison|versus|vs\.?|each|both)\b", re.I)


@dataclass
class ParsedQuery:
    text: str
    drugs: list[str] = field(default_factory=list)  # filter keys: ingredient ("metformin") or brand ("lopressor")
    sections: list[str] = field(default_factory=list)  # alias names
    is_comparison: bool = False
    is_change: bool = False
    year: str | None = None
    versions: list[str] = field(default_factory=list)  # explicit "version 7 ... version 8"
    mentions: list[DrugMention] = field(default_factory=list)
    ingredients: list[str] = field(default_factory=list)  # canonical ingredients of all mentions


_ROOT = Path(__file__).resolve().parents[3]


def _index_db(index) -> Path | None:
    """The DB the index was built from (meta.json "db"; a relative path is tried from cwd, then the repo,
    then LABELLENS_DB). Rows are filtered to the indexed set_ids, so a newer DB is still safe to read."""
    d = getattr(index, "index_dir", None)
    try:
        db = Path(json.loads((Path(d) / "meta.json").read_text())["db"]) if d else None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if db is None:
        return None
    for p in ([db] if db.is_absolute() else [Path.cwd() / db, _ROOT / db]) + [Path(DEFAULT_DB)]:
        if p.is_file():
            return p
    return None


def label_pairs(index) -> list[tuple[str | None, str | None]]:
    """(brand, generic) of every indexed label, read-only from the index's DB. Without a DB: each chunk
    drug name as a generic name (no brand links)."""
    set_ids = {getattr(c, "set_id", None) for c in index.chunks}
    db = _index_db(index)
    if db is not None:
        try:
            con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                rows = con.execute("SELECT set_id, brand, generic FROM labels").fetchall()
            finally:
                con.close()
            pairs = sorted({(b, g) for s, b, g in rows if s in set_ids}, key=lambda p: (p[0] or "", p[1] or ""))
            if pairs:
                return pairs
        except sqlite3.Error:
            pass
    return sorted({(None, n) for c in index.chunks for n in c.drug_names}, key=lambda p: p[1])


def drug_normalizer(index: Index) -> DrugNormalizer:
    """The index's DrugNormalizer, cached on the index object (rebuilt if the chunk count changes)."""
    cached = getattr(index, "_drug_norm", None)
    if cached is not None and cached[0] == len(index.chunks):
        return cached[1]
    norm = DrugNormalizer(label_pairs(index))
    try:
        index._drug_norm = (len(index.chunks), norm)
    except AttributeError:
        pass
    return norm


def drug_dictionary(index: Index) -> dict[str, str]:
    """lowercase surface form -> filter key (canonical ingredient or brand)."""
    return drug_normalizer(index).surfaces


def parse_query(q: str, index: Index) -> ParsedQuery:
    ql = q.lower()
    mentions = drug_normalizer(index).find(q)
    drugs = [m.key for m in mentions]
    ingredients = list(dict.fromkeys(i for m in mentions for i in m.ingredients))
    secs: list[str] = []
    for alias in sorted(SECTION_ALIASES, key=len, reverse=True):
        if alias in ql and not any(alias in s for s in secs):
            secs.append(alias)
    m = _YEAR.search(q)
    versions: list[str] = []
    for a, b in _VERSION.findall(q):
        for v in (a, b):
            if v and v not in versions and not (len(v) == 4 and v.startswith(("19", "20"))):
                versions.append(v)
    return ParsedQuery(
        text=q, drugs=drugs, sections=secs,
        is_comparison=len(drugs) > 1 or bool(re.search(r"\b(which|compare|versus|vs\.?)\b", ql)),
        is_change=bool(re.search(r"\b(change[sd]?|updated?|since|new|revis\w*|differ\w*)\b", ql))
        or len(versions) >= 2,
        year=(m.group(1) + m.group(2)) if m else None,
        versions=versions, mentions=mentions, ingredients=ingredients,
    )
