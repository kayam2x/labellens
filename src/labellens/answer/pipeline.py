"""Answer pipeline (spec 4.4): retrieve -> prompt -> LLM -> verify -> abstain/answer."""
from __future__ import annotations
import os
import re
import time
from typing import Any, Callable, Iterator

from .chunks import Chunk, to_chunk
from .llm import LLMClient, get_llm
from .prompt import build_messages, build_repair_messages
from .scope import ScopeGate
from .verify import best_span, get_scorer, has_citations, verify

# A question that names one of these sections must be answered from that section: small
# models happily quote a Warnings paragraph when asked for a boxed warning that doesn't exist.
SECTION_GATES = [
    (re.compile(r"\bbox(ed)? warning|black[- ]box", re.I), {"34066-1", "boxed warning"}),
    (re.compile(r"\bcontraindicat", re.I), {"34070-3", "contraindications"}),
]


def section_ok(question: str, cited_chunks: list[Chunk]) -> bool:
    for pat, ok in SECTION_GATES:
        if pat.search(question) and not any((c.section or "").strip().lower() in ok for c in cited_chunks):
            return False
    return True


def gated_subset(question: str, chunks: list[Chunk]) -> list[Chunk]:
    """Retrieved chunks that belong to the section(s) the question names (empty if none)."""
    keep = chunks
    for pat, ok in SECTION_GATES:
        if pat.search(question):
            keep = [c for c in keep if (c.section or "").strip().lower() in ok]
    return [] if keep is chunks else keep


ABSTAIN_TEXT = "Not found in the FDA labels I searched. I can't answer this reliably."
DISCLAIMER = "Not medical advice. Research and education only."


def _default_retrieve(question: str, **kw) -> list[Any]:
    from labellens.retrieve import retrieve   # owned by the retrieval builder
    return retrieve(question, **kw)


class Answerer:
    def __init__(self, llm: LLMClient | None = None,
                 retrieve_fn: Callable[..., list[Any]] | None = None,
                 top_k: int = 8, min_score: float | None = None,
                 max_drop_rate: float = 0.5, scorer=None, threshold: float | None = None,
                 repair: bool = True, scope: ScopeGate | None = None):
        self.llm = llm or get_llm()
        self.retrieve_fn = retrieve_fn or _default_retrieve
        self.top_k = top_k
        env = os.getenv("LABELLENS_MIN_SCORE")
        self.min_score = min_score if min_score is not None else (float(env) if env else None)
        self.max_drop_rate = max_drop_rate
        if scorer is None:   # resolve LABELLENS_VERIFIER once: an NLI scorer holds a model, never rebuild it per request
            scorer, default_t = get_scorer()
            threshold = default_t if threshold is None else threshold
        self.scorer, self.threshold = scorer, threshold
        self.scope = scope
        self.repair = repair and os.getenv("LABELLENS_REPAIR", "1") != "0"

    def get_chunks(self, question: str, filters: dict | None = None) -> list[Chunk]:
        kw = {"k": self.top_k}
        if filters:
            kw["filters"] = filters
        try:
            raw = self.retrieve_fn(question, **kw)
        except TypeError:   # retrieve() with a narrower signature
            raw = self.retrieve_fn(question)
        return [to_chunk(r) for r in (raw or [])][: self.top_k]

    def retrieval_ok(self, chunks: list[Chunk]) -> bool:
        if not chunks:
            return False
        return self.min_score is None or max(c.score for c in chunks) >= self.min_score

    def stream(self, question: str, filters: dict | None = None) -> Iterator[tuple[str, Any]]:
        """Yields ("token", str) while generating, then ("final", response_dict)."""
        t0 = time.perf_counter()
        self._usage, self._repaired = None, False
        chunks = self.get_chunks(question, filters)
        if not self.retrieval_ok(chunks):
            yield "final", self._response(None, chunks, t0, "low_retrieval_score")
            return
        if self.scope is not None:
            sr = self.scope.check(question, [c.text for c in chunks])
            if sr is not None:   # decided before the model runs: no tokens spent, nothing to hallucinate
                yield "final", self._response(None, chunks, t0, sr.reason, message=sr.message)
                return
        msgs = build_messages(question, chunks)
        parts = []
        try:
            for tok in self.llm.stream(msgs, chunks):
                parts.append(tok)
                yield "token", tok
        except Exception as e:  # noqa: BLE001 - model down/timeout/404: refuse, never 500 or half-answer
            yield "final", self._response(None, chunks, t0, "llm_error", raw=f"{type(e).__name__}: {e}"[:300])
            return
        raw = "".join(parts).strip()
        self._usage = dict(getattr(self.llm, "last_usage", {}) or {})
        self._repaired = False
        if raw and "NOT_FOUND" not in raw and self.repair and not has_citations(raw):
            # one cheap retry with a format reminder; tokens are not streamed (the API
            # replaces streamed tokens with the verified answer anyway)
            try:
                retry = "".join(self.llm.stream(build_repair_messages(msgs, raw), chunks)).strip()
            except Exception:  # noqa: BLE001
                retry = raw   # keep the first answer; the verifier decides
            u = getattr(self.llm, "last_usage", {}) or {}
            for k in ("prompt", "completion"):
                self._usage[k] = self._usage.get(k, 0) + u.get(k, 0)
            self._repaired, raw = True, retry
        if not raw or "NOT_FOUND" in raw:   # anywhere: a hedged half-answer is still a refusal
            yield "final", self._response(None, chunks, t0, "model_not_found", raw=raw)
            return
        vr = verify(raw, chunks, self.scorer, self.threshold)
        if not vr.kept or vr.drop_rate > self.max_drop_rate:
            yield "final", self._response(vr, chunks, t0, "unsupported_citations", raw=raw)
            return
        if not section_ok(question, [chunks[n - 1] for s in vr.kept for n in s.cited]):
            # The right section was retrieved but the model cited something else: regenerate
            # once from that section alone. If it was not retrieved, refusing is correct.
            subset = gated_subset(question, chunks)
            if subset:
                try:
                    raw2 = "".join(self.llm.stream(build_messages(question, subset), subset)).strip()
                except Exception:  # noqa: BLE001
                    raw2 = ""
                if raw2 and "NOT_FOUND" not in raw2:
                    vr2 = verify(raw2, subset, self.scorer, self.threshold)
                    if vr2.kept and vr2.drop_rate <= self.max_drop_rate and \
                            section_ok(question, [subset[n - 1] for s in vr2.kept for n in s.cited]):
                        self._repaired = True
                        yield "final", self._response(vr2, subset, t0, None, raw=raw2)
                        return
            yield "final", self._response(vr, chunks, t0, "section_mismatch", raw=raw)
            return
        yield "final", self._response(vr, chunks, t0, None, raw=raw)

    def ask(self, question: str, filters: dict | None = None) -> dict:
        final = None
        for kind, val in self.stream(question, filters):
            if kind == "final":
                final = val
        return final

    def _response(self, vr, chunks, t0, reason, raw: str = "", message: str | None = None) -> dict:
        usage = getattr(self, "_usage", None) or getattr(self.llm, "last_usage", {}) or {}
        citations, answer = [], (message or ABSTAIN_TEXT)
        abstained = reason is not None
        if not abstained:
            answer = " ".join(s.raw for s in vr.kept)
            used = sorted({n for s in vr.kept for n in s.cited})
            for n in used:
                c = chunks[n - 1]
                # span: the chunk sentence best supporting a kept sentence that cites n
                # (or, when n is never a best source, best_span of the first kept sentence citing it)
                sp = next((s.span for s in vr.kept if s.best_n == n and s.span), None) or \
                    next((best_span(s.text, c.text) for s in vr.kept if n in s.cited), None)
                start, end = sp if sp else (0, min(len(c.text), 240))
                citations.append({"n": n, "set_id": c.set_id, "version": c.version,
                                  "section": c.section, "span": c.text[start:end],
                                  "span_start": start, "span_end": end, "chunk_id": c.chunk_id})
        return {
            "answer": answer,
            "citations": citations,
            "abstained": abstained,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "tokens": {"prompt": usage.get("prompt", 0), "completion": usage.get("completion", 0)},
            # audit trail (G6) — extra fields beyond the spec minimum
            "abstain_reason": reason,
            "model": getattr(self.llm, "name", "unknown"),
            "raw_answer": raw,
            "repaired": getattr(self, "_repaired", False),
            "dropped_sentences": [s.text for s in vr.dropped] if vr else [],
            "verification": [{"sentence": s.text, "cited": s.cited, "supported": s.supported,
                              "score": s.score} for s in (vr.sentences if vr else [])],
            "retrieved": [{"n": i, "chunk_id": c.chunk_id, "set_id": c.set_id, "version": c.version,
                           "section": c.section, "score": c.score} for i, c in enumerate(chunks, 1)],
            "disclaimer": DISCLAIMER,
        }
