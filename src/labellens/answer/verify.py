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


# ---- citation parsing -------------------------------------------------------
# Small models write citations many ways: "[1]", "[1][2]", "[1, 2]", "[1-3]", "[Source 1]",
# "(1)", "(1, 2)", "(Source 2)", and put them before the sentence ("[1][2] The label...")
# as often as after it. normalize_citations() rewrites all of these to "[n]" and
# parse_answer() attaches each marker group to the sentence it belongs to.
_NUMLIST = r"\d+(?:\s*(?:,|-|–|and)\s*\d+)*"
_BRACKET = re.compile(r"\[\s*(?:(?:sources?|src|ref|doc(?:ument)?)\s*)?(" + _NUMLIST + r")\s*\]", re.I)
_PAREN_SRC = re.compile(r"\(\s*(?:sources?|src|ref|doc(?:ument)?)\s*(" + _NUMLIST + r")\s*\)", re.I)
_PAREN = re.compile(r"\(\s*(\d{1,2}(?:\s*,\s*\d{1,2})*)\s*\)")
_PLACEHOLDER = re.compile(r"\[\s*n\s*\]", re.I)
_GROUP = re.compile(r"((?:\[\d+\][ \t]*)+)")
_ENUM = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+")
_BOUND = re.compile(r"(?<=[.!?])[\"'”’)]*\s+")


def _expand(nums: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*(?:,|and)\s*", nums.strip()):
        m = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", part)
        if m:
            a, b = int(m[1]), int(m[2])
            out += list(range(a, b + 1)) if 0 < b - a <= 20 else [a, b]
        elif part.isdigit():
            out.append(int(part))
    return out


def normalize_citations(text: str) -> str:
    def rep(m): return "".join(f"[{n}]" for n in _expand(m[1]))
    text = _PLACEHOLDER.sub("", text)
    text = _BRACKET.sub(rep, text)
    text = _PAREN_SRC.sub(rep, text)
    return _PAREN.sub(rep, text)


@dataclass
class ParsedSentence:
    raw: str             # sentence with canonical [n] markers at the end
    text: str            # sentence without markers
    cited: list[int]
    inherited: bool = False   # citations borrowed from a neighbour in the same paragraph


def parse_answer(answer: str) -> list[ParsedSentence]:
    """Split an answer into sentences, attaching leading or trailing citation groups."""
    text = normalize_citations(answer.strip())
    leading = bool(re.match(r"\s*\[\d+\]", text))   # answer style: markers before sentences
    out: list[ParsedSentence] = []
    for para in re.split(r"\n+", text):
        para = _ENUM.sub("", para)
        sents: list[list] = []          # [text, cites]
        cur, cur_c, pending = "", [], []

        def close():
            nonlocal cur, cur_c, pending
            if cur.strip():
                sents.append([cur.strip(), cur_c + pending])
            elif cur_c and sents:
                sents[-1][1] += cur_c
            cur, cur_c, pending = "", [], []

        pieces = _GROUP.split(para)
        for i, piece in enumerate(pieces):
            if i % 2:   # marker group
                nums = [int(n) for n in CITE.findall(piece)]
                rest = "".join(pieces[i + 1:]).strip()
                if cur.strip():
                    cur_c += nums                      # "... exposure [1]." / "(1)," mid-sentence
                elif sents and (not leading or not rest or rest[0] in ".,;:"):
                    sents[-1][1] += nums               # "sentence. [1][2]" trailing style
                else:
                    pending += nums                    # "[1][2] The label..." leading style
                continue
            parts = _BOUND.split(piece)
            for j, part in enumerate(parts):
                if j < len(parts) - 1:
                    cur += part
                    close()
                else:
                    cur += part
                    if re.search(r"[.!?][\"'”’)]*\s*$", part) and part.strip():
                        close()
        close()
        # sentences ending with ":" are list headers, not claims
        sents = [s for s in sents if not s[0].rstrip().endswith(":")]
        # uncited sentences inherit from the nearest cited sentence in the paragraph
        # (forward for leading style, else the next cited one); the verifier still checks them
        inh = [False] * len(sents)
        for k, s in enumerate(sents):
            if s[1]:
                continue
            order = list(range(k - 1, -1, -1)) + list(range(k + 1, len(sents))) if leading \
                else list(range(k + 1, len(sents))) + list(range(k - 1, -1, -1))
            src = next((m for m in order if sents[m][1] and not inh[m]), None)
            if src is not None:
                s[1], inh[k] = list(sents[src][1]), True
        for (t, c), h in zip(sents, inh):
            clean = re.sub(r"\s*\[\d+\]", "", t).strip()
            clean = re.sub(r"\s+([.,;:!?])", r"\1", clean)
            if not clean:
                continue
            cited = list(dict.fromkeys(c))
            body = clean[:-1] if clean[-1:] in ".!?" else clean
            end = clean[-1] if clean[-1:] in ".!?" else "."
            raw = body + ("".join(f" [{n}]" for n in cited[:1]) + "".join(f"[{n}]" for n in cited[1:])) + end
            out.append(ParsedSentence(raw, clean, cited, h))
    return out


def has_citations(answer: str) -> bool:
    """True if at least one sentence with content words carries a citation."""
    return any(p.cited and content_words(p.text) for p in parse_answer(answer))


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
    for p in parse_answer(answer):
        text = p.text
        if not content_words(text):
            continue   # "[n]", "Sources:" etc. carry no claim; never count them as support
        valid = [n for n in p.cited if 1 <= n <= len(chunks)]
        best_s, best_n = 0.0, None
        for n in valid:
            s = scorer(text, chunks[n - 1].text)
            if s > best_s:
                best_s, best_n = s, n
        ok = bool(valid) and best_s >= threshold
        span = best_span(text, chunks[best_n - 1].text) if best_n else None
        res.sentences.append(SentenceCheck(text, p.raw, valid, ok, round(best_s, 3), best_n, span))
    return res
