"""Lightweight query parsing: drug names (dictionary from the index) + section intent.

RxNorm-lite: the dictionary is the set of brand/generic names in the index, plus
first-word forms ("metformin" for "METFORMIN HYDROCHLORIDE").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from labellens.index.store import Index
from .core import SECTION_ALIASES

_YEAR = re.compile(r"\b(?:since|after|from|before|as of|in)\s+(19|20)(\d{2})\b", re.I)


@dataclass
class ParsedQuery:
    text: str
    drugs: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)  # alias names
    is_comparison: bool = False
    is_change: bool = False
    year: str | None = None


def drug_dictionary(index: Index) -> dict[str, str]:
    """lowercase surface form -> canonical drug name."""
    d: dict[str, str] = {}
    for c in index.chunks:
        for n in c.drug_names:
            d.setdefault(n.lower(), n)
            first = n.split()[0].lower()
            if len(first) >= 4:
                d.setdefault(first, n)
    return d


def parse_query(q: str, index: Index) -> ParsedQuery:
    ql = q.lower()
    dd = drug_dictionary(index)
    drugs: list[str] = []
    for form in sorted(dd, key=len, reverse=True):
        if re.search(r"\b" + re.escape(form) + r"\b", ql) and dd[form] not in drugs:
            drugs.append(dd[form])
    secs: list[str] = []
    for alias in sorted(SECTION_ALIASES, key=len, reverse=True):
        if alias in ql and not any(alias in s for s in secs):
            secs.append(alias)
    m = _YEAR.search(q)
    return ParsedQuery(
        text=q, drugs=drugs, sections=secs,
        is_comparison=len(drugs) > 1 or bool(re.search(r"\b(which|compare|versus|vs\.?)\b", ql)),
        is_change=bool(re.search(r"\b(change[sd]?|updated?|since|new|revis\w*|differ\w*)\b", ql)),
        year=(m.group(1) + m.group(2)) if m else None,
    )
