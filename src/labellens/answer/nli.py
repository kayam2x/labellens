"""Stage 2 of the citation verifier: NLI entailment (issue #2, docs/spec-verifier-nli.md).

Stage 1 is the deterministic rule layer in `verify.lexical_score` (quantities, negation, direction,
content-word overlap). It is cheap and runs first on every sentence. Stage 2 asks an NLI model whether
the cited chunk entails the sentence, and runs only where Stage 1 leaves the question open:

    Stage 1 score              Stage 2 (NLI)                     final score
    0.0 (a rule veto)          not run                           0.0
    below `floor`              not run                           the lexical score
    floor .. threshold         entailment -> lifted to support   t + (1 - t) * p(entailment)
      ("ambiguous")            contradiction                     0.0
                               neutral                           the lexical score
    threshold or more          contradiction -> veto             0.0
      ("passed")               entailment or neutral             the lexical score

so `score >= threshold` keeps meaning "supported" and `verify()` needs no change. Nothing here changes the
deployed default: `LABELLENS_VERIFIER` stays `lexical` and the threshold stays 0.6 until the hybrid is
tuned on the tune split.

NLI backends are pluggable (`NLIBackend`): `FakeNLI` is a deterministic heuristic stand-in used when
`LABELLENS_MODELS=fake` (tests, offline dev; never for evals), `CrossEncoderNLI` wraps a local
sentence-transformers cross-encoder, loaded on first use, on CPU by default.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Protocol, Sequence

from .verify import _GAP, _agrees, _canon, content_words, lexical_score, split_sentences

log = logging.getLogger(__name__)

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
# label order of the default model (its config.id2label); other models are read from their config
DEFAULT_LABEL_ORDER = ("contradiction", "entailment", "neutral")


@dataclass(frozen=True)
class NLIProbs:
    entailment: float
    contradiction: float
    neutral: float

    @property
    def label(self) -> str:
        return max(("entailment", "contradiction", "neutral"), key=lambda k: getattr(self, k))


class NLIBackend(Protocol):
    name: str

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIProbs]:
        """One NLIProbs per (premise, hypothesis) pair, in order."""
        ...


@dataclass(frozen=True)
class NLIConfig:
    """Stage 2 knobs. All untuned starting points; set from the tune split only (never the test split)."""
    model: str = DEFAULT_NLI_MODEL
    device: str = "cpu"          # cpu | mps | cuda | auto (auto: cuda, then mps, then cpu)
    batch_size: int = 16
    max_length: int = 512
    floor: float = 0.3           # Stage 1 overlap below this is rejected without asking the model
    entail_min: float = 0.5      # p(entailment) needed to rescue an ambiguous sentence
    contra_min: float = 0.5      # p(contradiction) needed to veto a sentence Stage 1 passed
    max_premises: int = 3        # best-overlapping evidence sentences sent to the model per claim
    max_chars: int = 1200        # evidence this short is also sent whole

    @classmethod
    def from_env(cls) -> "NLIConfig":
        e = os.environ.get
        return cls(model=e("LABELLENS_NLI_MODEL", cls.model),
                   device=e("LABELLENS_NLI_DEVICE", cls.device),
                   batch_size=int(e("LABELLENS_NLI_BATCH", cls.batch_size)),
                   max_length=int(e("LABELLENS_NLI_MAX_LENGTH", cls.max_length)),
                   floor=float(e("LABELLENS_NLI_FLOOR", cls.floor)),
                   entail_min=float(e("LABELLENS_NLI_ENTAIL", cls.entail_min)),
                   contra_min=float(e("LABELLENS_NLI_CONTRA", cls.contra_min)),
                   max_premises=int(e("LABELLENS_NLI_PREMISES", cls.max_premises)),
                   max_chars=int(e("LABELLENS_NLI_MAX_CHARS", cls.max_chars)))


# ---- real backend -------------------------------------------------------------------------------
def pick_device(pref: str | None) -> str:
    pref = (pref or "cpu").lower()
    if pref != "auto":
        return pref
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _softmax_rows(rows) -> list[list[float]]:
    import numpy as np
    a = np.asarray(rows, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if np.all(a >= 0) and np.allclose(a.sum(axis=1), 1.0, atol=1e-4):
        return a.tolist()   # the model already returned probabilities
    a = np.exp(a - a.max(axis=1, keepdims=True))
    return (a / a.sum(axis=1, keepdims=True)).tolist()


class CrossEncoderNLI:
    """A local sentence-transformers NLI cross-encoder. Nothing is imported or loaded until the first
    `predict`. On MPS, unsupported ops fall back to CPU (PYTORCH_ENABLE_MPS_FALLBACK); if the model still
    fails on a GPU device it is reloaded on CPU once. Fails loudly if the model cannot load: an eval must
    never silently score with a stand-in."""

    def __init__(self, model: str | None = None, device: str | None = None, batch_size: int = 16,
                 max_length: int = 512):
        self.model_name = model or DEFAULT_NLI_MODEL
        self.device_pref = device or "cpu"
        self.batch_size, self.max_length = batch_size, max_length
        self.device: str | None = None
        self._model = None
        self._order: tuple[str, ...] = DEFAULT_LABEL_ORDER
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"nli:{self.model_name}"

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self, device: str | None = None) -> None:
        with self._lock:
            if self._model is not None and device is None:
                return
            dev = device or pick_device(self.device_pref)
            if dev == "mps":
                os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            from sentence_transformers import CrossEncoder   # optional dependency
            model = CrossEncoder(self.model_name, device=dev, max_length=self.max_length)
            self._order = _label_order(model)
            self._model, self.device = model, dev
            log.info("NLI model %s loaded on %s, labels %s", self.model_name, dev, self._order)

    def _raw(self, pairs: list[tuple[str, str]]):
        return self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False,
                                   convert_to_numpy=True)

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIProbs]:
        pairs = [(p, h) for p, h in pairs]
        if not pairs:
            return []
        self._load()
        try:
            rows = self._raw(pairs)
        except RuntimeError as exc:
            if self.device == "cpu":
                raise
            log.warning("NLI on %s failed (%s); reloading on cpu", self.device, exc)
            self._load(device="cpu")
            rows = self._raw(pairs)
        idx = {k: self._order.index(k) for k in ("entailment", "contradiction", "neutral")}
        return [NLIProbs(r[idx["entailment"]], r[idx["contradiction"]], r[idx["neutral"]])
                for r in _softmax_rows(rows)]


def _label_order(model) -> tuple[str, ...]:
    cfg = getattr(model, "config", None) or getattr(getattr(model, "model", None), "config", None)
    id2label = getattr(cfg, "id2label", None) or {}
    labels = tuple(str(id2label[i]).lower() for i in sorted(id2label, key=int)) if id2label else ()
    if {"entailment", "contradiction", "neutral"} <= set(labels):
        return labels
    if labels:
        raise ValueError(f"not a 3-way NLI model: labels {labels}")
    log.warning("NLI model has no id2label; assuming %s", DEFAULT_LABEL_ORDER)
    return DEFAULT_LABEL_ORDER


# ---- fake backend -------------------------------------------------------------------------------
# A deterministic stand-in so the hybrid runs offline (LABELLENS_MODELS=fake). It is a few documented
# heuristics, not a model: passing a test with it proves the plumbing, not real NLI accuracy.
#   contradiction: a Stage 1 rule disagrees (quantity, negation, direction), or the claim uses a term
#     from a contrast set (daily/weekly, once/twice, adults/pediatric, mild/moderate/severe, routes,
#     continue/discontinue, ...) that the premise lacks while the premise has another term of that set
#   entailment: no contradiction, every claim quantity is in the premise, and >= 75% of the claim's
#     content words are too, after dose-limit paraphrases ("maximum dose is", "do not exceed", "no more
#     than", "up to") are folded into one word
#   neutral: otherwise
_LIMIT = re.compile(r"\b(?:the\s+)?maximum(?:\s+(?:recommended|daily|total|single))*\s+(?:dose|dosage)\s+(?:is|of)\b|"
                    r"\b(?:do|should|must)\s+not\s+exceed\b|\bnot\s+to\s+exceed\b|\b(?:no|not)\s+more\s+than\b|"
                    r"\bup\s+to\b", re.I)
_TIMES = ((re.compile(r"\bthree\s+times\b", re.I), " thrice "), (re.compile(r"\bfour\s+times\b", re.I), " fourtimes "))
_SYN = {"day": "daily", "week": "weekly", "month": "monthly", "adult": "adults", "child": "pediatric",
        "children": "pediatric", "orally": "oral", "intravenously": "intravenous",
        "subcutaneously": "subcutaneous", "intramuscularly": "intramuscular", "topically": "topical",
        "continued": "continue", "continuing": "continue", "discontinued": "discontinue",
        "discontinuing": "discontinue"}
_CONTRAST = ({"daily", "weekly", "monthly"}, {"once", "twice", "thrice", "fourtimes"}, {"adults", "pediatric"},
             {"oral", "intravenous", "subcutaneous", "intramuscular", "topical"}, {"mild", "moderate", "severe"},
             {"continue", "discontinue"}, {"safe", "unsafe"}, {"recommended", "inadvisable"})
_W = re.compile(r"[a-z0-9]+")
_ENT = NLIProbs(entailment=0.9, contradiction=0.03, neutral=0.07)
_CON = NLIProbs(entailment=0.03, contradiction=0.9, neutral=0.07)
_NEU = NLIProbs(entailment=0.1, contradiction=0.1, neutral=0.8)


def _fold(text: str) -> tuple[str, set[str]]:
    canon, qs = _canon(text)
    canon = _LIMIT.sub(" doselimit ", canon)
    for rx, rep in _TIMES:
        canon = rx.sub(rep, canon)
    return canon, {q.tok for q in qs}


def _norm(words) -> set[str]:
    return {_SYN.get(w, w) for w in words}


def fake_label(premise: str, hypothesis: str) -> str:
    pc, pq = _fold(premise)
    hc, hq = _fold(hypothesis)
    hw, pw = _norm(content_words(hc)), _norm(content_words(pc))
    if not hw:
        return "neutral"
    if hq and pq and not hq <= pq:
        return "contradiction"     # a different amount of the same thing
    if not _agrees(hc, content_words(hc), pc):
        return "contradiction"     # opposite polarity or direction
    hall, pall = _norm(_W.findall(hc.lower())), _norm(_W.findall(pc.lower()))
    for s in _CONTRAST:
        mine = hall & s
        if mine and not mine <= pall and (pall & s) - mine:
            return "contradiction"
    if hq <= pq and len(hw & pw) / len(hw) >= 0.75:
        return "entailment"
    return "neutral"


class FakeNLI:
    name = "fake-nli"

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[NLIProbs]:
        return [{"entailment": _ENT, "contradiction": _CON}.get(fake_label(p, h), _NEU) for p, h in pairs]


def _fake_models() -> bool:
    return os.environ.get("LABELLENS_MODELS", "").lower() == "fake"


def get_nli_backend(cfg: NLIConfig | None = None) -> NLIBackend:
    """FakeNLI when LABELLENS_MODELS=fake or LABELLENS_NLI_MODEL=fake; otherwise the cross-encoder
    (not loaded until first use)."""
    cfg = cfg or NLIConfig.from_env()
    if _fake_models() or cfg.model == "fake":
        return FakeNLI()
    return CrossEncoderNLI(cfg.model, cfg.device, cfg.batch_size, cfg.max_length)


# ---- premises and decision ----------------------------------------------------------------------
def premises(claim: str, evidence: str, k: int = 3, max_chars: int = 1200) -> list[str]:
    """What the model reads for one claim: the k evidence sentences that share the most content words
    with it (a list item keeps the header above it, "... contraindicated in:"), plus the whole evidence
    when it is short enough for the model's context."""
    cw = content_words(_canon(claim)[0])
    sents = split_sentences(evidence)
    scored = []
    for i, s in enumerate(sents):
        if s.rstrip().endswith(":"):
            continue   # a bare list header asserts nothing; its items carry it
        head = sents[i - 1] if i and sents[i - 1].rstrip().endswith(":") else ""
        text = f"{head} {s}".strip()
        n = len(cw & content_words(_canon(text)[0]))
        if n:
            scored.append((n, -i, text))
    out = [t for _, _, t in sorted(scored, reverse=True)[:k]]
    if len(evidence) <= max_chars or not out:
        out.append(evidence[:max_chars])
    return list(dict.fromkeys(out))


def decide(probs: Sequence[NLIProbs], entail_min: float, contra_min: float) -> tuple[str, NLIProbs | None]:
    """Entailment by any premise wins (a label can forbid X in one sentence and allow it in another);
    otherwise a confident contradiction; otherwise neutral."""
    if not probs:
        return "neutral", None
    best_e = max(probs, key=lambda p: p.entailment)
    if best_e.entailment >= entail_min and best_e.label == "entailment":
        return "entailment", best_e
    best_c = max(probs, key=lambda p: p.contradiction)
    if best_c.contradiction >= contra_min and best_c.label == "contradiction":
        return "contradiction", best_c
    return "neutral", best_e


# ---- scorers --------------------------------------------------------------------------------------
@dataclass
class HybridVerdict:
    score: float
    stage: str                  # "rule" (Stage 1 veto), "gap", "low-overlap", or "nli"
    lexical: float
    label: str | None = None    # NLI decision when stage == "nli"
    nli: NLIProbs | None = None


class HybridScorer:
    """Stage 1 rules first; Stage 2 NLI only on sentences Stage 1 passed or found ambiguous. Use as a
    `verify.Scorer` (call it) with the same threshold; `check()` says which stage decided."""

    def __init__(self, nli: NLIBackend, threshold: float = 0.6, cfg: NLIConfig | None = None):
        self.nli, self.threshold, self.cfg = nli, threshold, cfg or NLIConfig()
        self.calls = 0   # NLI batches run, for tests and cost reporting

    def check(self, claim: str, evidence: str) -> HybridVerdict:
        lex = lexical_score(claim, evidence)
        if lex <= 0.0:
            return HybridVerdict(0.0, "rule", lex)
        if _GAP.search(claim):
            return HybridVerdict(lex, "gap", lex)     # "not mentioned in the sources": nothing to entail
        if lex < self.cfg.floor:
            return HybridVerdict(lex, "low-overlap", lex)
        prem = premises(claim, evidence, self.cfg.max_premises, self.cfg.max_chars)
        self.calls += 1
        label, p = decide(self.nli.predict([(e, claim) for e in prem]), self.cfg.entail_min, self.cfg.contra_min)
        t = self.threshold
        if label == "contradiction":
            score = 0.0
        elif label == "entailment" and lex < t:
            score = t + (1 - t) * p.entailment
        else:
            score = lex
        return HybridVerdict(score, "nli", lex, label, p)

    def __call__(self, claim: str, evidence: str) -> float:
        return self.check(claim, evidence).score


class NLIScorer:
    """NLI only (`LABELLENS_VERIFIER=nli`): the best p(entailment) over the premises. No rule layer."""

    def __init__(self, nli: NLIBackend | None = None, cfg: NLIConfig | None = None):
        self.cfg = cfg or NLIConfig.from_env()
        self.nli = nli or get_nli_backend(self.cfg)

    def __call__(self, claim: str, evidence: str) -> float:
        prem = premises(claim, evidence, self.cfg.max_premises, self.cfg.max_chars)
        return max((p.entailment for p in self.nli.predict([(e, claim) for e in prem])), default=0.0)
