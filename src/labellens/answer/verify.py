"""Citation support verifier.

Default is a fast lexical verifier (content-word + number overlap against the cited
chunk). An optional NLI verifier (sentence-transformers CrossEncoder) can be plugged in
with LABELLENS_VERIFIER=nli. Each sentence must be supported by at least one cited chunk.
"""
from __future__ import annotations
import os
import re
from dataclasses import dataclass, field
from typing import Protocol

from .chunks import Chunk

CITE = re.compile(r"\[(\d+)\]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])|(?<=\])\s+(?=[A-Z0-9(])|\n+")
_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUM = re.compile(r"\d+(?:\.\d+)?")
STOP = set("""a an the and or of to in on for with by is are was were be been as at it its this that these
those from may can not no than then there their which who whom whose when what why how should would could
does do did has have had if into also such other any all each per label drug patients patient use used""".split())


@dataclass
class SentenceCheck:
    text: str              # sentence without citation markers
    raw: str               # sentence as generated
    cited: list[int]
    supported: bool
    score: float
    best_n: int | None = None
    span: tuple[int, int] | None = None   # char offsets in best chunk text


@dataclass
class VerifyResult:
    sentences: list[SentenceCheck] = field(default_factory=list)

    @property
    def kept(self): return [s for s in self.sentences if s.supported]
    @property
    def dropped(self): return [s for s in self.sentences if not s.supported]
    @property
    def drop_rate(self):
        return len(self.dropped) / len(self.sentences) if self.sentences else 1.0


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text.strip()) if s and s.strip()]


def content_words(s: str) -> set[str]:
    return {w for w in _WORD.findall(s.lower()) if w not in STOP and (len(w) > 2 or w.isdigit())}


def best_span(sentence: str, chunk_text: str) -> tuple[int, int]:
    """Char offsets of the chunk sentence that best overlaps `sentence`."""
    words = content_words(sentence)
    best, best_score, pos = (0, min(len(chunk_text), 200)), -1.0, 0
    for piece in split_sentences(chunk_text):
        start = chunk_text.find(piece, pos)
        if start < 0:
            continue
        pos = start + len(piece)
        sc = len(words & content_words(piece))
        if sc > best_score:
            best, best_score = (start, start + len(piece)), sc
    return best


class Scorer(Protocol):
    def __call__(self, claim: str, evidence: str) -> float: ...


def lexical_score(claim: str, evidence: str) -> float:
    cw = content_words(claim)
    if not cw:
        return 1.0
    ev = content_words(evidence)
    nums = set(_NUM.findall(claim))
    if nums and not nums <= set(_NUM.findall(evidence)):
        return 0.0   # a number that isn't in the source is never supported
    return len(cw & ev) / len(cw)


class NLIScorer:
    def __init__(self, model: str = "cross-encoder/nli-deberta-v3-xsmall"):
        from sentence_transformers import CrossEncoder  # optional dep
        self.model = CrossEncoder(model)

    def __call__(self, claim, evidence):
        import numpy as np
        logits = self.model.predict([(evidence, claim)])[0]
        p = np.exp(logits - logits.max()); p /= p.sum()
        return float(p[1])   # label order: contradiction, entailment, neutral


def get_scorer(name: str | None = None) -> tuple[Scorer, float]:
    name = (name or os.getenv("LABELLENS_VERIFIER", "lexical")).lower()
    if name == "nli":
        return NLIScorer(), 0.5
    return lexical_score, float(os.getenv("LABELLENS_SUPPORT_THRESHOLD", "0.6"))


def verify(answer: str, chunks: list[Chunk], scorer: Scorer | None = None,
           threshold: float | None = None) -> VerifyResult:
    if scorer is None:
        scorer, default_t = get_scorer()
        threshold = default_t if threshold is None else threshold
    threshold = 0.6 if threshold is None else threshold
    res = VerifyResult()
    for raw in split_sentences(answer):
        cited = [int(n) for n in CITE.findall(raw)]
        text = re.sub(r"\s*(\[\d+\])+", "", raw).strip()
        if not text:
            continue
        valid = [n for n in cited if 1 <= n <= len(chunks)]
        best_s, best_n = 0.0, None
        for n in valid:
            s = scorer(text, chunks[n - 1].text)
            if s > best_s:
                best_s, best_n = s, n
        ok = bool(valid) and best_s >= threshold
        span = best_span(text, chunks[best_n - 1].text) if best_n else None
        res.sentences.append(SentenceCheck(text, raw, valid, ok, round(best_s, 3), best_n, span))
    return res
