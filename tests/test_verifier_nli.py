"""Stage 2 NLI verifier (docs/spec-verifier-nli.md, issue #2).

Four layers of tests:
1. orchestration with a scripted NLI backend: which stage decides, and when the model is (not) asked
2. the deterministic fake NLI used under LABELLENS_MODELS=fake: entailment / contradiction / neutral
3. the hybrid (Stage 1 + fake Stage 2) through the public verify(): the whole adversarial suite unmarked,
   with the fake backend (plumbing only; real NLI unmeasured), plus subtle paraphrased negation and dosage / indication contradictions Stage 1 misses
4. configuration and the real cross-encoder backend (with a stand-in sentence_transformers: no download),
   including that the model is built and loaded once per process, not once per verify() call

Passing (2) and (3) proves the plumbing, not real NLI accuracy: the real model is measured by the eval
on the tune split.
"""
import subprocess
import sys
import types
from pathlib import Path

import pytest

import labellens.answer.nli as nli_mod
from labellens.answer import Answerer, StubLLM, verify
from labellens.answer.chunks import to_chunk
from labellens.answer.nli import (CrossEncoderNLI, FakeNLI, HybridScorer, NLIConfig, NLIProbs, NLIScorer,
                                  decide, fake_label, get_nli_backend, pick_device, premises)
from labellens.answer.verify import get_scorer, lexical_score

from test_verifier_adversarial import CASES as ADVERSARIAL

SRC = str(Path(__file__).resolve().parents[1] / "src")
ENT = NLIProbs(entailment=0.9, contradiction=0.03, neutral=0.07)
CON = NLIProbs(entailment=0.03, contradiction=0.9, neutral=0.07)
NEU = NLIProbs(entailment=0.1, contradiction=0.1, neutral=0.8)


class Scripted:
    """Returns one fixed answer and records every (premise, hypothesis) pair it was asked about."""
    name = "scripted"

    def __init__(self, probs: NLIProbs):
        self.probs, self.pairs = probs, []

    def predict(self, pairs):
        self.pairs += list(pairs)
        return [self.probs] * len(pairs)


def chunk(text: str):
    return to_chunk({"chunk_id": "a:1:x:0", "set_id": "fx", "version": "1", "section": "Label",
                     "score": 1.0, "text": text})


def supported(claim: str, source: str, scorer) -> bool:
    sentences = verify(f"{claim} [1]", [chunk(source)], scorer=scorer, threshold=0.6).sentences
    assert len(sentences) == 1
    return sentences[0].supported


# ---- 1. orchestration ---------------------------------------------------------------------------
PASSED = ("The dose is 5 mg daily.", "The dose is 5 mg weekly.")                 # lexical 0.67
AMBIGUOUS = ("The maximum dose is 2 g per day.", "Do not exceed 2000 mg per day.")  # lexical 0.33
VETOED = ("Metformin should be used in patients with severe renal impairment.",
          "Metformin should not be used in patients with severe renal impairment.")
LOW = ("Warfarin dosing is guided by INR monitoring.", "Store tablets at room temperature away from INR light.")


def test_stage1_bands_of_the_fixtures():
    assert lexical_score(*PASSED) >= 0.6
    assert 0.3 <= lexical_score(*AMBIGUOUS) < 0.6
    assert lexical_score(*VETOED) == 0.0
    assert 0 < lexical_score(*LOW) < 0.3


@pytest.mark.parametrize("probs", [ENT, CON, NEU], ids=["ent", "con", "neu"])
def test_rule_veto_never_asks_the_model(probs):
    nli = Scripted(probs)
    v = HybridScorer(nli).check(*VETOED)
    assert (v.stage, v.score, nli.pairs) == ("rule", 0.0, [])


def test_low_overlap_never_asks_the_model():
    nli = Scripted(ENT)
    v = HybridScorer(nli).check(*LOW)
    assert v.stage == "low-overlap" and v.score < 0.6 and nli.pairs == []


def test_gap_statement_never_asks_the_model():
    nli = Scripted(CON)
    v = HybridScorer(nli).check("Simvastatin: not mentioned in the sources.", "Simvastatin is a statin.")
    assert v.stage == "gap" and nli.pairs == []


def test_passed_sentence_is_vetoed_by_contradiction():
    v = HybridScorer(Scripted(CON)).check(*PASSED)
    assert (v.stage, v.label, v.score) == ("nli", "contradiction", 0.0)


@pytest.mark.parametrize("probs", [NEU, ENT], ids=["neutral", "entailment"])
def test_passed_sentence_keeps_its_lexical_score(probs):
    v = HybridScorer(Scripted(probs)).check(*PASSED)
    assert v.score == pytest.approx(lexical_score(*PASSED))


def test_ambiguous_sentence_is_rescued_by_entailment():
    v = HybridScorer(Scripted(ENT), threshold=0.6).check(*AMBIGUOUS)
    assert v.label == "entailment"
    assert v.score == pytest.approx(0.6 + 0.4 * 0.9)


@pytest.mark.parametrize("probs", [NEU, CON], ids=["neutral", "contradiction"])
def test_ambiguous_sentence_is_not_rescued_otherwise(probs):
    v = HybridScorer(Scripted(probs)).check(*AMBIGUOUS)
    assert v.score < 0.6


def test_weak_entailment_does_not_rescue():
    weak = NLIProbs(entailment=0.45, contradiction=0.25, neutral=0.30)
    assert HybridScorer(Scripted(weak)).check(*AMBIGUOUS).score < 0.6


def test_model_reads_premise_first_and_the_claim_as_hypothesis():
    nli = Scripted(NEU)
    HybridScorer(nli).check(*PASSED)
    assert nli.pairs and all(h == PASSED[0] for _, h in nli.pairs)
    assert all(p in PASSED[1] for p, _ in nli.pairs)


def test_decide_entailment_from_one_premise_beats_contradiction_from_another():
    assert decide([CON, ENT], 0.5, 0.5)[0] == "entailment"
    assert decide([CON, NEU], 0.5, 0.5)[0] == "contradiction"
    assert decide([NEU], 0.5, 0.5)[0] == "neutral"
    assert decide([], 0.5, 0.5) == ("neutral", None)


def test_premises_pick_the_best_sentences_and_keep_list_headers():
    ev = "Store at room temperature. Codeine is contraindicated in:\n• Severe asthma.\n• Children under 12."
    ps = premises("Codeine is contraindicated in severe asthma.", ev, k=1, max_chars=0)
    assert ps == ["Codeine is contraindicated in: • Severe asthma."]
    assert ev in premises("Codeine is contraindicated in severe asthma.", ev, k=1, max_chars=2000)


def test_through_verify_only_open_sentences_reach_the_model():
    nli = Scripted(NEU)
    answer = ("Metformin should be used in patients with severe renal impairment [1]. "
              "Metformin should not be used in patients with severe renal impairment [1].")
    res = verify(answer, [chunk(VETOED[1])], scorer=HybridScorer(nli), threshold=0.6)
    assert [s.supported for s in res.sentences] == [False, True]
    assert {h for _, h in nli.pairs} == {"Metformin should not be used in patients with severe renal impairment."}


# ---- 2. fake NLI ----------------------------------------------------------------------------------
FAKE = [
    # (premise, hypothesis, label)
    ("Do not exceed 2000 mg per day.", "The maximum dose is 2 g per day.", "entailment"),
    ("Take the tablet with food and water.", "Take the tablet with food.", "entailment"),
    ("The dose is 5 mg weekly.", "The dose is 5 mg daily.", "contradiction"),
    ("The recommended dose is 10 mg once daily.", "The recommended dose is 10 mg twice daily.", "contradiction"),
    ("The recommended dose is 10 mg three times daily.", "The recommended dose is 10 mg twice daily.", "contradiction"),
    ("No dose adjustment is needed in mild or moderate renal impairment.",
     "No dose adjustment is needed in severe renal impairment.", "contradiction"),
    ("Drug X is indicated for the treatment of hypertension in pediatric patients.",
     "Drug X is indicated for the treatment of hypertension in adults.", "contradiction"),
    ("Administer by intravenous infusion only.", "Administer orally.", "contradiction"),
    ("Advise women to discontinue breastfeeding during treatment.",
     "Breastfeeding may continue during treatment.", "contradiction"),
    ("Drug X is inadvisable in patients with severe hepatic impairment.",
     "Drug X is recommended in patients with severe hepatic impairment.", "contradiction"),
    ("Metformin should not be used in severe renal impairment.",
     "Metformin should be used in severe renal impairment.", "contradiction"),
    ("The dose is 5 mcg daily.", "The dose is 5 mg daily.", "contradiction"),
    ("The dose is 5 mg.", "The dose is 5 mg daily.", "neutral"),
    ("Drug X is indicated for hypertension.", "Drug X reduces mortality after myocardial infarction.", "neutral"),
    ("No dose adjustment is needed in mild, moderate or severe renal impairment.",
     "No dose adjustment is needed in severe renal impairment.", "entailment"),
]


@pytest.mark.parametrize("premise,hypothesis,label", FAKE, ids=[f"{c[2]}-{i}" for i, c in enumerate(FAKE)])
def test_fake_nli_label(premise, hypothesis, label):
    assert fake_label(premise, hypothesis) == label
    assert FakeNLI().predict([(premise, hypothesis)])[0].label == label


def test_fake_nli_is_deterministic():
    pairs = [(p, h) for p, h, _ in FAKE]
    assert FakeNLI().predict(pairs) == FakeNLI().predict(pairs)


# ---- 3. hybrid through verify() ---------------------------------------------------------------------
def _unmarked(params):
    return [pytest.param(*p.values, id=p.id) for p in params]


@pytest.mark.parametrize("claim,source,expected", _unmarked(ADVERSARIAL))
def test_adversarial_suite_through_the_hybrid(claim, source, expected):
    """The same cases as test_verifier_adversarial.py, unmarked, with the fake backend (plumbing only; real NLI unmeasured): Stage 2 owns the two that Stage 1
    leaves open (paraphrase-maximum-vs-not-exceed, period-daily-vs-weekly)."""
    assert supported(claim, source, HybridScorer(FakeNLI())) is expected


# claims that sit in Stage 1's pass band (no cue, high overlap) yet contradict the source
STAGE2_ONLY = [
    pytest.param("Breastfeeding may continue during treatment.",
                 "Advise women to discontinue breastfeeding during treatment.", id="paraphrased-neg-discontinue"),
    pytest.param("Drug X is recommended in patients with severe hepatic impairment.",
                 "Drug X is inadvisable in patients with severe hepatic impairment.", id="paraphrased-neg-inadvisable"),
    pytest.param("The recommended dose is 10 mg twice daily.",
                 "The recommended dose is 10 mg once daily.", id="dosage-frequency"),
    pytest.param("No dose adjustment is needed in severe renal impairment.",
                 "No dose adjustment is needed in mild or moderate renal impairment.", id="dosage-severity"),
    pytest.param("Drug X is indicated for the treatment of hypertension in adults.",
                 "Drug X is indicated for the treatment of hypertension in pediatric patients.",
                 id="indication-population"),
]


@pytest.mark.parametrize("claim,source", STAGE2_ONLY)
def test_contradictions_stage1_misses_are_caught_by_stage2(claim, source):
    assert supported(claim, source, lexical_score) is True        # Stage 1 alone is fooled
    assert supported(claim, source, HybridScorer(FakeNLI())) is False


def test_faithful_paraphrase_is_kept_by_the_hybrid():
    assert supported("The maximum dose is 2 g per day.", "Do not exceed 2000 mg per day.", lexical_score) is False
    assert supported("The maximum dose is 2 g per day.", "Do not exceed 2000 mg per day.",
                     HybridScorer(FakeNLI())) is True


# ---- 4. configuration -----------------------------------------------------------------------------
@pytest.fixture
def clean_env(monkeypatch):
    for k in ("LABELLENS_VERIFIER", "LABELLENS_SUPPORT_THRESHOLD", "LABELLENS_NLI_MODEL", "LABELLENS_NLI_DEVICE",
              "LABELLENS_NLI_FLOOR", "LABELLENS_NLI_ENTAIL", "LABELLENS_NLI_CONTRA"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LABELLENS_MODELS", "fake")
    monkeypatch.setattr(sys.modules["labellens.answer.verify"], "_SCORERS", {})   # no scorer leaks between tests
    return monkeypatch


def test_deployed_default_is_unchanged(clean_env):
    assert get_scorer() == (lexical_score, 0.6)


@pytest.mark.parametrize("value", ["", "   ", "\t"])
def test_empty_verifier_env_means_lexical(clean_env, value):
    """LABELLENS_VERIFIER= (empty or blank, e.g. from a .env template) is the default, not an error."""
    clean_env.setenv("LABELLENS_VERIFIER", value)
    assert get_scorer() == (lexical_score, 0.6)


def test_hybrid_uses_the_fake_backend_offline_and_the_same_threshold(clean_env):
    clean_env.setenv("LABELLENS_VERIFIER", "hybrid")
    scorer, t = get_scorer()
    assert isinstance(scorer, HybridScorer) and isinstance(scorer.nli, FakeNLI)
    assert t == scorer.threshold == 0.6
    clean_env.setenv("LABELLENS_SUPPORT_THRESHOLD", "0.7")
    scorer, t = get_scorer()
    assert t == scorer.threshold == 0.7


def test_nli_only_mode_keeps_its_threshold(clean_env):
    scorer, t = get_scorer("nli")
    assert isinstance(scorer, NLIScorer) and t == 0.5
    assert scorer("The maximum dose is 2 g per day.", "Do not exceed 2000 mg per day.") == pytest.approx(0.9)


def test_unknown_verifier_is_an_error(clean_env):
    with pytest.raises(ValueError):
        get_scorer("hybird")


def test_stage2_knobs_come_from_env(clean_env):
    clean_env.setenv("LABELLENS_NLI_FLOOR", "0.2")
    clean_env.setenv("LABELLENS_NLI_ENTAIL", "0.7")
    clean_env.setenv("LABELLENS_NLI_DEVICE", "auto")
    cfg = NLIConfig.from_env()
    assert (cfg.floor, cfg.entail_min, cfg.contra_min, cfg.device) == (0.2, 0.7, 0.5, "auto")
    clean_env.setenv("LABELLENS_VERIFIER", "hybrid")
    assert get_scorer()[0].cfg.floor == 0.2


def test_default_path_never_imports_the_nli_module():
    code = ("import sys, labellens.answer as a; from labellens.answer.verify import get_scorer; get_scorer(); "
            "a.verify('Take 5 mg [1].', []); print('labellens.answer.nli' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env={"PYTHONPATH": SRC, "LABELLENS_MODELS": "fake", "PATH": ""})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


def test_backend_selection(clean_env):
    assert isinstance(get_nli_backend(), FakeNLI)
    clean_env.setenv("LABELLENS_MODELS", "real")
    be = get_nli_backend()
    assert isinstance(be, CrossEncoderNLI) and not be.loaded
    clean_env.setenv("LABELLENS_NLI_MODEL", "fake")
    assert isinstance(get_nli_backend(), FakeNLI)


# ---- 4b. real backend, with a stand-in sentence_transformers ---------------------------------------
class _Cfg:
    def __init__(self, id2label):
        self.id2label = id2label


def _fake_st(monkeypatch, id2label, logits, fail_on=()):
    made = []

    class CrossEncoder:
        def __init__(self, name, device=None, max_length=None):
            self.name, self.device, self.max_length = name, device, max_length
            self.config = _Cfg(id2label)
            made.append(self)

        def predict(self, pairs, **kw):
            if self.device in fail_on:
                raise RuntimeError(f"op not implemented on {self.device}")
            return [logits] * len(pairs)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=CrossEncoder))
    return made


def test_cross_encoder_loads_lazily_and_reads_label_order(monkeypatch):
    made = _fake_st(monkeypatch, {0: "ENTAILMENT", 1: "neutral", 2: "contradiction"}, [3.0, 0.0, 0.0])
    be = CrossEncoderNLI("some/nli-model", device="cpu", max_length=256)
    assert not be.loaded and made == []
    assert be.predict([]) == [] and made == []
    (p,) = be.predict([("premise", "hypothesis")])
    (m,) = made
    assert (m.name, m.device, m.max_length) == ("some/nli-model", "cpu", 256)
    assert p.label == "entailment" and p.entailment > 0.9
    assert p.entailment + p.contradiction + p.neutral == pytest.approx(1.0)
    be.predict([("a", "b")])
    assert len(made) == 1   # loaded once


def test_cross_encoder_default_order_matches_the_default_model(monkeypatch):
    _fake_st(monkeypatch, {0: "contradiction", 1: "entailment", 2: "neutral"}, [0.0, 0.0, 4.0])
    assert CrossEncoderNLI().predict([("a", "b")])[0].label == "neutral"


def test_cross_encoder_rejects_a_non_nli_model(monkeypatch):
    _fake_st(monkeypatch, {0: "negative", 1: "positive"}, [0.0, 1.0])
    with pytest.raises(ValueError):
        CrossEncoderNLI().predict([("a", "b")])


def test_cross_encoder_falls_back_to_cpu_when_mps_fails(monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "unset")   # restored to absent after the test
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK")
    made = _fake_st(monkeypatch, {0: "contradiction", 1: "entailment", 2: "neutral"}, [5.0, 0.0, 0.0],
                    fail_on=("mps",))
    be = CrossEncoderNLI(device="mps")
    assert be.predict([("a", "b")])[0].label == "contradiction"
    assert [m.device for m in made] == ["mps", "cpu"] and be.device == "cpu"
    import os
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"


def test_pick_device(monkeypatch):
    torch = pytest.importorskip("torch")
    assert pick_device(None) == "cpu" and pick_device("MPS") == "mps"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert pick_device("auto") == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device("auto") == "cpu"


# ---- 4c. one model per process, not per request ---------------------------------------------------
def _count_backends(monkeypatch):
    built = []

    class Counted(nli_mod.CrossEncoderNLI):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            built.append(self)

    monkeypatch.setattr(nli_mod, "CrossEncoderNLI", Counted)
    return built


@pytest.fixture
def real_hybrid(clean_env):
    """LABELLENS_VERIFIER=hybrid with the real backend class over a stand-in sentence_transformers."""
    clean_env.setenv("LABELLENS_MODELS", "real")
    clean_env.setenv("LABELLENS_VERIFIER", "hybrid")
    loaded = _fake_st(clean_env, {0: "contradiction", 1: "entailment", 2: "neutral"}, [0.0, 3.0, 0.0])
    return _count_backends(clean_env), loaded


def test_repeated_verify_does_not_recreate_the_nli_model(real_hybrid):
    built, loaded = real_hybrid
    for _ in range(3):
        vr = verify("The maximum dose is 2 g per day [1].", [chunk("Do not exceed 2000 mg per day.")])
        assert vr.sentences[0].supported   # the ambiguous band: Stage 2 ran and rescued it
    assert len(built) == 1 and built[0].loaded   # one CrossEncoderNLI ...
    assert len(loaded) == 1                      # ... and its model loaded once, not once per call


def test_answerer_builds_its_scorer_once(real_hybrid):
    built, loaded = real_hybrid
    src = chunk("The maximum dose is 2000 mg per day. Do not exceed 2000 mg per day.")
    a = Answerer(llm=StubLLM(), retrieve_fn=lambda q, **k: [src])
    assert isinstance(a.scorer, HybridScorer) and a.threshold == 0.6 and len(built) == 1
    scorer = a.scorer
    for _ in range(3):
        a.ask("What is the maximum dose per day?")
    assert a.scorer is scorer and len(built) == 1 and built[0].loaded and len(loaded) == 1
