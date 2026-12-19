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


# Critic re-check, finding 1: brand words are matched as whole words, and a hyphen-joined name is one word.
DEPO = ["Paul C, et al. Depot medroxyprogesterone (Depo-Provera) and risk of breast cancer. "
        "Medroxyprogesterone acetate injectable suspension 150 mg/mL for intramuscular use."]


@pytest.mark.parametrize("q,text,brand", [
    ("what is the provera dose for amenorrhea", DEPO, "provera"),      # "provera" is not "depo-provera"
    ("what is the max cialis dose", ["Refer to a specialist. Tadalafil 20 mg (ADCIRCA) for PAH."], "cialis"),
    ("max viagra dose", ["viagra-like headache was not reported. Revatio 20 mg."], "viagra"),
])
def test_brand_inside_another_word_or_a_hyphenated_name_does_not_count(q, text, brand):
    r = PAH_GATE.check(q, text)
    assert r is not None and r.reason == "unknown_drug" and r.detail.lower() == brand


def test_brand_as_a_whole_word_of_the_retrieved_text_still_counts():
    assert PAH_GATE.check("what is the provera dose", ["PROVERA tablets 10 mg daily for 5 to 10 days."]) is None
    assert PAH_GATE.check("depo-provera dosing", DEPO) is None
    assert PAH_GATE.check("max cialis dose", ["CIALIS, 5 mg once daily."]) is None


# Critic re-check, finding 2: only distinct-product brands are refused in any case. A single-product brand
# alias passes when its ingredient's label is retrieved.
METFORMIN = ["Metformin hydrochloride tablets: lactic acidosis. Maximum dose 2550 mg per day."]
ATORVASTATIN = ["Atorvastatin calcium: grapefruit juice increases exposure."]
METOPROLOL = ["Metoprolol succinate extended-release tablets: do not stop abruptly."]


@pytest.mark.parametrize("q,text", [
    ("glucophage dosing", METFORMIN),
    ("what is the max glucophage dose", METFORMIN),
    ("What is the max Glucophage dose?", METFORMIN),       # capitalized: was refused by the cap check
    ("max dose of glucophage", METFORMIN),                 # "dose of X" slot
    ("lipitor and grapefruit", ATORVASTATIN),
    ("Does Lipitor interact with grapefruit?", ATORVASTATIN),
    ("toprol-xl dosing", METOPROLOL),
    ("Is stopping Toprol-XL abruptly dangerous?", METOPROLOL),
])
def test_brand_alias_passes_when_its_ingredient_label_is_retrieved(q, text):
    assert PAH_GATE.check(q, text) is None


@pytest.mark.parametrize("q", ["max dose of glucophage", "What is the max Glucophage dose?"])
def test_brand_alias_without_its_ingredient_label_is_checked_as_before(q):
    assert PAH_GATE.check(q, REVATIO).detail.lower() == "glucophage"


@pytest.mark.parametrize("q,text,brand", [
    ("what is the max viagra dose", REVATIO, "viagra"),
    ("what is the provera dose for amenorrhea", DEPO, "provera"),
    ("zometa dosing in renal impairment", ["Zoledronic acid 5 mg (Reclast) once yearly for osteoporosis."], "zometa"),
    ("exjade starting dose", ["Deferasirox film-coated tablets (Jadenu) 14 mg/kg."], "exjade"),
])
def test_distinct_product_brands_are_still_refused_with_the_other_products_label(q, text, brand):
    r = PAH_GATE.check(q, text)
    assert r is not None and r.reason == "unknown_drug" and r.detail.lower() == brand


# Critic nit 1: a known single-product brand alias in any case is refused when neither its ingredient's label
# is retrieved, nor it is a corpus name, nor a whole word of the retrieved text.
@pytest.mark.parametrize("q,brand", [
    ("max xarelto dose", "xarelto"),
    ("max coumadin dose", "coumadin"),
    ("Lipitor max dose?", "lipitor"),
])
def test_known_brand_alias_in_any_case_is_refused_against_unrelated_text(q, brand):
    r = PAH_GATE.check(q, REVATIO)
    assert r is not None and r.reason == "unknown_drug" and r.detail.lower() == brand


def test_brand_alias_still_passes_via_corpus_name_or_whole_word_in_text():
    assert GATE.check("max coumadin dose", REVATIO) is None                      # corpus name
    assert PAH_GATE.check("max xarelto dose", ["XARELTO 20 mg once daily."]) is None   # whole word in text
