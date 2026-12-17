import pytest
from labellens.answer import Answerer
from labellens.answer.scope import ScopeGate

CHUNKS = [{"chunk_id": "w:1", "set_id": "fx-warfarin", "version": "1", "section": "Drug Interactions",
           "score": 0.9, "text": "Fluconazole may increase warfarin exposure."}]


class FixedLLM:
    name = "fixed"
    def __init__(self, text): self.text = text
    def stream(self, messages, chunks):
        yield self.text

GATE = ScopeGate({"warfarin", "metformin", "coumadin", "dosage", "administration", "adverse", "reactions"})


def test_non_us_place_is_refused_with_scope_message():
    r = GATE.check("Is warfarin available over the counter in Canada?", [])
    assert r and r.reason == "outside_jurisdiction" and "US FDA" in r.message and "Canada" in r.message


def test_unknown_brand_is_refused_unless_it_appears_in_retrieved_text():
    q = "What is the maximum daily dose of Zentrovix?"
    assert GATE.check(q, ["Warfarin text"]).reason == "unknown_drug"
    assert GATE.check(q, ["...Zentrovix is indicated..."]) is None   # present in retrieved label text


def test_known_names_sections_and_sentence_start_pass():
    assert GATE.check("What does the Adverse Reactions section say about Coumadin?", []) is None
    assert GATE.check("Warfarin dosing in renal impairment?", []) is None   # first word is never flagged
    assert GATE.check("what is the max dose of metformin", []) is None


def test_answerer_refuses_before_calling_the_model():
    class Boom(FixedLLM):
        def stream(self, messages, chunks):
            raise AssertionError("model must not run")
    a = Answerer(llm=Boom("x"), retrieve_fn=lambda q, **k: CHUNKS, scope=GATE)
    r = a.ask("Is warfarin sold over the counter in Canada?")
    assert r["abstained"] and r["abstain_reason"] == "outside_jurisdiction" and "Canada" in r["answer"]
    r = a.ask("What is the maximum daily dose of Zentrovix?")
    assert r["abstained"] and r["abstain_reason"] == "unknown_drug" and "Zentrovix" in r["answer"]


# Critic blocker 1: known brands are checked whatever their case, not only when capitalized.
REVATIO = ["REVATIO is indicated for pulmonary arterial hypertension. The dose is 20 mg three times a day."]
PAH_GATE = ScopeGate({"sildenafil", "revatio", "citrate", "dose", "dosing", "nitrates", "lopressor"})


@pytest.mark.parametrize("q", [
    "what is the max viagra dose",          # lowercase, no "dose of X" slot, not capitalized
    "is viagra ok with nitrates",
    "What is the max Viagra dose?",
    "VIAGRA dosing",
    "max dose of viagra",
])
def test_lowercase_brand_not_in_corpus_is_refused_with_a_revatio_only_label(q):
    r = PAH_GATE.check(q, REVATIO)
    assert r is not None and r.reason == "unknown_drug" and r.detail.lower() == "viagra"


def test_brand_passes_when_retrieved_text_names_it_or_it_is_a_corpus_label():
    assert PAH_GATE.check("is viagra ok with nitrates", ["Do not use with PDE5 inhibitors such as VIAGRA."]) is None
    assert PAH_GATE.check("what is the revatio dose", REVATIO) is None
    assert PAH_GATE.check("lopressor dosing", []) is None
    assert PAH_GATE.check("glucophage dosing", ["metformin text"]).reason == "unknown_drug"
    assert PAH_GATE.check("toprol-xl dosing", ["metoprolol succinate text"]).detail == "toprol-xl"
