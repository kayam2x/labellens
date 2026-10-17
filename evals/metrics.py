"""Eval metrics. Pure functions over (set_id, section[, version]) keys."""
from __future__ import annotations

import math


def _key(x) -> tuple:
    g = x.get if isinstance(x, dict) else (lambda k, d=None: getattr(x, k, d))
    return (g("set_id"), g("section") or g("loinc_code"), g("version"))


def is_relevant(item, gold: list[dict]) -> bool:
    s, sec, v = _key(item)
    return any(s == g["set_id"] and sec == g["section"] and (not g.get("version") or str(v) == str(g["version"]))
               for g in gold)


def recall_at_k(retrieved: list, gold: list[dict], k: int) -> float:
    """Fraction of gold entries hit by at least one of the top-k results."""
    if not gold:
        return 0.0
    top = retrieved[:k]
    return sum(any(is_relevant(r, [g]) for r in top) for g in gold) / len(gold)


def reciprocal_rank(retrieved: list, gold: list[dict]) -> float:
    for i, r in enumerate(retrieved, 1):
        if is_relevant(r, gold):
            return 1.0 / i
    return 0.0


def citation_precision(citations: list, gold: list[dict]) -> float | None:
    """Share of an answer's citations that point at a gold section. None if no citations."""
    if not citations:
        return None
    return sum(is_relevant(c, gold) for c in citations) / len(citations)


def abstention_correct(abstained: bool, answerable: bool) -> bool:
    return bool(abstained) != bool(answerable)


def percentile(xs: list[float], p: float) -> float | None:
    """Nearest-rank-with-interpolation percentile (numpy 'linear')."""
    if not xs:
        return None
    s = sorted(xs)
    pos = (len(s) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def best_threshold(pos_scores: list[float], neg_scores: list[float]) -> tuple[float | None, float | None]:
    """Pick the abstain floor on top-1 retrieval score that maximizes accuracy.
    pos = answerable questions (should pass), neg = G5 (should be refused)."""
    if not pos_scores and not neg_scores:
        return None, None
    cands = sorted(set(pos_scores + neg_scores))
    cands = [cands[0] - 1e-9] + [(a + b) / 2 for a, b in zip(cands, cands[1:])] + [cands[-1] + 1e-9]
    n = len(pos_scores) + len(neg_scores)
    best = max(cands, key=lambda t: (sum(s >= t for s in pos_scores) + sum(s < t for s in neg_scores), -abs(t)))
    acc = (sum(s >= best for s in pos_scores) + sum(s < best for s in neg_scores)) / n
    return best, acc
