"""Lightweight query parsing: drug names (dictionary from the index) + section intent.

RxNorm-lite: the dictionary is the set of brand/generic names in the index, plus
first-word forms ("metformin" for "METFORMIN HYDROCHLORIDE").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from labellens.index.store import Index
from .core import SECTION_ALIASES

_VERSION = re.compile(r"\b(?:versions?|v)\s*(\d{1,4})\b(?:\s*(?:and|to|vs\.?|,|-)\s*(?:version\s*|v\s*)?(\d{1,4})\b)?", re.I)
_YEAR = re.compile(r"\b(?:since|after|from|before|as of|in)\s+(19|20)(\d{2})\b", re.I)


# "Which of A, B and C ...": wording that asks about the drugs side by side. Two drug names alone
# are not enough ("does X's label warn about Y" names two drugs but asks about one label).
CROSS_DRUG_CUE = re.compile(r"\b(which|compare|comparison|versus|vs\.?|each|both)\b", re.I)


@dataclass
class ParsedQuery:
    text: str
    drugs: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)  # alias names
    is_comparison: bool = False
    is_change: bool = False
    year: str | None = None
    versions: list[str] = field(default_factory=list)  # explicit "version 7 ... version 8"


def drug_dictionary(index: Index) -> dict[str, str]:
    """lowercase surface form -> canonical drug name. Cached on the index object."""
    cached = getattr(index, "_drug_dict", None)
    if cached is not None and cached[0] == len(index.chunks):
        return cached[1]
    d: dict[str, str] = {}
    for c in index.chunks:
        for n in c.drug_names:
            d.setdefault(n.lower(), n)
            first = n.split()[0].lower()
            if len(first) >= 4:
                d.setdefault(first, n)
    try:
        index._drug_dict = (len(index.chunks), d)
    except AttributeError:
        pass
    return d


def _query_words(ql: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", ql))


def parse_query(q: str, index: Index) -> ParsedQuery:
    ql = q.lower()
    dd = drug_dictionary(index)
    drugs: list[str] = []
    words = _query_words(ql)
    for form in sorted(dd, key=len, reverse=True):
        # cheap pre-check: every word of the form must appear in the query
        if not all(w in words for w in re.findall(r"[a-z0-9]+", form)):
            continue
        if re.search(r"\b" + re.escape(form) + r"\b", ql) and dd[form] not in drugs:
            drugs.append(dd[form])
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
        versions=versions,
    )
