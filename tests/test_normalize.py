"""Drug-name normalization before retrieval (issue #3, docs/spec-rxnorm-normalize.md).

Pure unit tests run on (brand, generic) pairs copied from the real corpus, so the tricky
names (salts, kits, strengths, gases, blood bags) are the ones the product actually sees. The wiring
tests at the bottom use the tiny fixture index (fake models, no network).
"""
import json
import os
import random
import sqlite3
from pathlib import Path

import pytest

os.environ.setdefault("LABELLENS_MODELS", "fake")

from labellens.retrieve.drug_aliases import (ALIASES, BRAND_ALIASES,  # noqa: E402
                                             DISTINCT_PRODUCT_BRANDS, SYNONYMS)
from labellens.retrieve.normalize import (DrugNormalizer, _usable,  # noqa: E402
                                          canonical_ingredient, ingredients_of)

# (brand, generic) exactly as stored in labels(brand, generic) of the real corpus.
REAL_PAIRS = [
    ("Metformin Hydrochloride", "METFORMIN HYDROCHLORIDE"),
    ("ZITUVIMET", "SITAGLIPTIN AND METFORMIN HYDROCHLORIDE"),
    ("Lopressor", "METOPROLOL TARTRATE"),
    ("Metoprolol Tartrate", "METOPROLOL TARTRATE"),
    ("Metoprolol Succinate", "METOPROLOL SUCCINATE ER TABLETS"),
    ("FARXIGA", "DAPAGLIFLOZIN"),
    ("ENTRESTO", "SACUBITRIL AND VALSARTAN"),
    ("ORFADIN", "NITISINONE"),
    ("NITYR", "NITISINONE"),
    ("Atorvastatin calcium", "ATORVASTATIN CALCIUM"),
    ("Calcium Acetate", "CALCIUM ACETATE"),
    ("Sodium Chloride", "SODIUM CHLORIDE"),
    ("Potassium Chloride", "POTASSIUM CHLORIDE"),
    ("Potassium Chloride Extended-Release", "POTASSIUM CHLORIDE"),
    ("Sodium Fluoride 5000 ppm Sensitive", "SODIUM FLUORIDE1.1%, POTASSIUM NITRATE 5%"),
    ("Gelato APF", "SODIUM FLUORIDE"),
    ("Hailey 1.5/30", "NORETHINDRONE ACETATE AND ETHINYL ESTRADIOL"),
    ("Iclevia", "LEVONORGESTREL AND ETHINYL ESTRADIOL"),
    ("Estradiol", "ESTRADIOL"),
    ("Anticoagulant Citrate Dextrose (ACD-A)",
     "DEXTROSE MONOHYDRATE, SODIUM CITRATE, UNSPECIFIED FORM, AND CITRIC ACID MONOHYDRATE"),
    ("ANIMAL ANTIGEN", "FELISCATUSHAIR,BOSTAURUSHAIR,PHOSPHORUS,PULSATILLA,SULFUR"),
    ("DASH Chlorhexidine Gluconate 0.12% Oral Rinse", "CHLORHEXIDINE GLUCONATE 0.12% ORAL RINSE"),
    ("Air", "AIR"),
    ("Oxygen", "OXYGEN"),
    ("Nitrogen", "NITROGEN"),
    ("Nitrous Oxide", "NITROUS OXIDE"),
    ("DEXTROSE", "DEXTROSE MONOHYDRATE"),
    ("Heparin Sodium", "HEPARIN SODIUM"),
    ("Lisinopril", "LISINOPRIL"),
    ("Lisinopril and Hydrochlorothiazide", "LISINOPRIL AND HYDROCHLOROTHIAZIDE"),
    ("Hydrochlorothiazide", "HYDROCHLOROTHIAZIDE"),
    ("Dexamethasone Sodium Phosphate", "DEXAMETHASONE SODIUM PHOSPHATE"),
    ("Lupron Depot", "LEUPROLIDE ACETATE"),
    ("Vabrinty", "LEUPROLIDE ACETATE"),
    ("Travoprost Ophthalmic Solution, 0.004%", "TRAVOPROST OPHTHALMIC SOLUTION, 0.004%"),
    ("Phytonadione", "PHYTONADIONE"),
    ("Valacyclovir Hydrochloride", "VALACYCLOVIR"),
    ("Guanfacine", "GAUNFACINE"),
    ("Potassium Chloride in Dextrose", "DEXTROSE MONOHYDRATE AND POTASSIUM CHLORIDE INJECTION, SOLUTION"),
    ("esmolol hydrochloride in sodium chloride", "ESMOLOL HYDROCHLORIDE IN SODIUM CHLORIDE"),
    ("Esomeprazole Magnesium", "ESOMEPRAZOLE MAGNESIUM"),
    ("lithium carbonate", "LITHIUM CARBONATE"),
    ("Dyural 40 Kit", "METHYLPREDNISOLONE ACETATE, LIDOCAINE HYDROCHLORIDE, BUPIVACAINE HYDROCHLORIDE, "
                      "POVIDINE IODINE, SODIUM CHLORIDE, ISOPROPYL ALCOHOL"),
    ("Dyural 80 Kit", "METHYLPREDNISOLONE ACETATE, LIDOCAINE HYDROCHLORIDE, BUPIVACAINE HYDROCHLORIDE, "
                      "POVIDINE IODINE, SODIUM CHLORIDE, ISOPROPYL ALCOHOL"),
    ("Ampicillin and Sulbactam", "AMPICILLIN SODIUM AND SULBACTAM SODIUM"),
    ("Natazia", "ESTRADIOL VALERATE AND ESTRADIOL VALERATE/DIENOGEST"),
    ("Paroxetine", "PAROXETINE HYDROCHLORIDE HEMIHYDRATE"),
]


@pytest.fixture(scope="module")
def norm():
    return DrugNormalizer(REAL_PAIRS)


def keys(norm, q):
    return [m.key for m in norm.find(q)]


# ---------------- canonical ingredient ----------------
@pytest.mark.parametrize("name,want", [
    ("Metformin Hydrochloride", "metformin"),
    ("METFORMIN HCL", "metformin"),
    ("DEXAMETHASONE SODIUM PHOSPHATE", "dexamethasone"),
    ("METOPROLOL SUCCINATE ER TABLETS", "metoprolol"),
    ("PAROXETINE HYDROCHLORIDE HEMIHYDRATE", "paroxetine"),
    ("CHLORHEXIDINE GLUCONATE 0.12% ORAL RINSE", "chlorhexidine"),
    ("Duloxetine Delayed-Release", "duloxetine"),
    ("Oxybutynin Chloride Extended Release", "oxybutynin"),
    ("PENICILLIN G BENZATHINE", "penicillin g"),
    ("ESOMEPRAZOLE MAGNESIUM", "esomeprazole"),
    ("AZACITIDINE FOR", "azacitidine"),
    ("BACLOFEN INJECTION", "baclofen"),
    # the salt is the ingredient: nothing but ion/salt words would be left
    ("SODIUM CHLORIDE", "sodium chloride"),
    ("POTASSIUM CHLORIDE", "potassium chloride"),
    ("Potassium Chloride Extended-Release", "potassium chloride"),
    ("CALCIUM ACETATE", "calcium acetate"),
    ("LITHIUM CARBONATE", "lithium carbonate"),
    ("MAGNESIUM SULFATE", "magnesium sulfate"),
    ("SODIUM FLUORIDE1.1%", "sodium fluoride"),
    # not salts
    ("ZOLEDRONIC ACID", "zoledronic acid"),
    ("ICOSAPENT ETHYL", "icosapent ethyl"),
    ("NITROUS OXIDE", "nitrous oxide"),
    ("AMPHOTERICIN B", "amphotericin b"),
    # nothing drug-like left
    ("HYDROCHLORIDE", ""),
    ("MONOHYDRATE", ""),
    ("0.004%", ""),
    ("30", ""),
    ("UNSPECIFIED FORM", ""),
])
def test_canonical_ingredient(name, want):
    assert canonical_ingredient(name) == want


def test_canonical_is_a_prefix_of_the_name_so_it_works_as_a_substring_filter():
    for brand, generic in REAL_PAIRS:
        for part in (brand, generic):
            c = canonical_ingredient(part)
            assert part.lower().startswith(c), (part, c)


@pytest.mark.parametrize("generic,want", [
    ("SITAGLIPTIN AND METFORMIN HYDROCHLORIDE", ("sitagliptin", "metformin")),
    ("AMPICILLIN SODIUM AND SULBACTAM SODIUM", ("ampicillin", "sulbactam")),
    ("ESMOLOL HYDROCHLORIDE IN SODIUM CHLORIDE", ("esmolol", "sodium chloride")),
    ("DEXTROSE MONOHYDRATE, SODIUM CITRATE, UNSPECIFIED FORM, AND CITRIC ACID MONOHYDRATE",
     ("dextrose", "sodium citrate", "citric acid")),
    ("ESTRADIOL VALERATE AND ESTRADIOL VALERATE/DIENOGEST", ("estradiol", "dienogest")),
    ("TRAVOPROST OPHTHALMIC SOLUTION, 0.004%", ("travoprost",)),
    ("METFORMIN HYDROCHLORIDE", ("metformin",)),
    ("", ()),
    (None, ()),
])
def test_ingredients_of(generic, want):
    assert ingredients_of(generic) == want


# ---------------- salt forms and generic names ----------------
@pytest.mark.parametrize("q,want", [
    ("What is the boxed warning for metformin hydrochloride?", ["metformin"]),
    ("Max dose of metformin HCl?", ["metformin"]),
    ("metformin dosing in renal impairment", ["metformin"]),
    ("Does METOPROLOL SUCCINATE cause bradycardia?", ["metoprolol"]),
    ("Does atorvastatin calcium interact with heparin sodium?", ["atorvastatin", "heparin"]),
    ("Dexamethasone sodium phosphate storage", ["dexamethasone"]),
    ("Is LISINOPRIL's cough listed?", ["lisinopril"]),
    ("valacyclovir hydrochloride in renal impairment", ["valacyclovir"]),
    ("ethinyl estradiol and levonorgestrel clotting risk", ["ethinyl estradiol", "levonorgestrel"]),
])
def test_salt_forms_and_generics_normalize_to_the_ingredient(norm, q, want):
    assert keys(norm, q) == want


def test_ingredient_mention_carries_kind_and_ingredients(norm):
    (m,) = norm.find("metformin hydrochloride boxed warning")
    assert (m.key, m.kind, m.ingredients) == ("metformin", "ingredient", ("metformin",))
    assert m.surface == "metformin hydrochloride"


# ---------------- brands ----------------
def test_brand_only_query_keeps_the_exact_brand_filter(norm):
    (m,) = norm.find("What does Lopressor say about abrupt cessation?")
    assert (m.key, m.kind, m.ingredients) == ("lopressor", "brand", ("metoprolol",))


def test_combination_brand_carries_all_ingredients(norm):
    (m,) = norm.find("Does Zituvimet cause lactic acidosis?")
    assert (m.key, m.kind, m.ingredients) == ("zituvimet", "brand", ("sitagliptin", "metformin"))


def test_brand_and_its_generic_merge_into_the_ingredient(norm):
    assert keys(norm, "Compare Lopressor and metoprolol tartrate dosing") == ["metoprolol"]
    assert keys(norm, "Farxiga (dapagliflozin) and ketoacidosis") == ["dapagliflozin"]
    assert keys(norm, "Lupron Depot vs leuprolide") == ["leuprolide"]


def test_two_brands_of_one_ingredient_stay_two_drugs(norm):
    assert keys(norm, "Which of Orfadin and Nityr mention corneal toxicity?") == ["orfadin", "nityr"]


def test_combination_brand_never_merges_with_a_single_ingredient(norm):
    assert keys(norm, "Zituvimet versus metformin: lactic acidosis") == ["zituvimet", "metformin"]
    assert keys(norm, "Entresto and valsartan: hyperkalemia") == ["entresto", "valsartan"]


def test_combination_brand_with_all_its_ingredients_is_not_counted_three_times(norm):
    # Critic nit 2: "Entresto, sacubitril and valsartan" was 3 drugs (brand + both ingredients).
    assert keys(norm, "Entresto, sacubitril and valsartan: angioedema") == ["sacubitril", "valsartan"]
    assert keys(norm, "sacubitril and valsartan (Entresto) angioedema") == ["sacubitril", "valsartan"]
    assert keys(norm, "Zituvimet, sitagliptin and metformin") == ["sitagliptin", "metformin"]


def test_two_brands_of_one_ingredient_stay_two_drugs_even_when_one_is_an_alias(norm):
    # Critic nit 3: Toprol-XL (brand alias -> metoprolol) used to cancel Lopressor as if it were the ingredient.
    ms = norm.find("Lopressor vs Toprol-XL: which mentions abrupt cessation?")
    assert [(m.key, m.kind) for m in ms] == [("lopressor", "brand"), ("metoprolol", "brand_alias")]
    assert keys(norm, "Toprol-XL and metoprolol tartrate") == ["metoprolol"]


def test_brand_first_word_and_form_words(norm):
    (m,) = norm.find("Is Lupron safe in pregnancy?")
    assert (m.key, m.ingredients) == ("lupron", ("leuprolide",))
    assert keys(norm, "Dyural kit contents") == ["dyural"]   # 40 and 80 kits: one key matches both


def test_generic_style_brand_is_an_ingredient_not_a_brand(norm):
    # "Guanfacine" is the brand column; the generic column has the typo GAUNFACINE. Still found.
    assert keys(norm, "guanfacine and hypotension") == ["guanfacine"]
    (m,) = norm.find("Valacyclovir Hydrochloride dosing")
    assert m.kind == "ingredient"


# ---------------- multi-drug queries ----------------
@pytest.mark.parametrize("q,want", [
    ("Which of Farxiga, Entresto and lisinopril mention hypotension?", ["farxiga", "entresto", "lisinopril"]),
    ("Which of lisinopril and hydrochlorothiazide mention cough?", ["lisinopril", "hydrochlorothiazide"]),
    ("Compare potassium chloride and sodium chloride infusion rates", ["potassium chloride", "sodium chloride"]),
    ("esomeprazole, metformin, dapagliflozin and heparin", ["esomeprazole", "metformin", "dapagliflozin", "heparin"]),
])
def test_multi_drug_queries_keep_query_order(norm, q, want):
    assert keys(norm, q) == want


# ---------------- aliases ----------------
@pytest.mark.parametrize("q,want", [
    ("What is the boxed warning for Glucophage?", ["metformin"]),
    ("HCTZ and photosensitivity", ["hydrochlorothiazide"]),
    ("vitamin K dosing for warfarin reversal", ["phytonadione"]),
    ("Glucophage (metformin) lactic acidosis", ["metformin"]),
    ("Which of Toprol-XL and Glucophage mention hypoglycemia?", ["metoprolol", "metformin"]),
])
def test_aliases_map_to_corpus_ingredients(norm, q, want):
    assert keys(norm, q) == want
    kinds = {m.surface.lower(): m.kind for m in norm.find(q)}
    assert all(kinds[s] == "alias" for s in ("hctz", "vitamin k") if s in kinds)
    assert all(kinds[s] == "brand_alias" for s in ("glucophage", "toprol-xl") if s in kinds)


def test_alias_to_an_ingredient_not_in_the_corpus_is_ignored(norm):
    assert "warfarin" not in norm.ingredients          # the real corpus has no warfarin label
    assert keys(norm, "Coumadin and vitamin K") == ["phytonadione"]


def test_corpus_names_win_over_aliases_and_the_table_is_extensible():
    n = DrugNormalizer(REAL_PAIRS, aliases={"lopressor": "lisinopril", "glucophage xr": "metformin"})
    assert keys(n, "Lopressor") == ["lopressor"]
    assert keys(n, "Glucophage XR dosing") == ["metformin"]


def test_alias_table_is_lowercase_and_points_at_canonical_ingredients():
    for alias, ingredient in {**ALIASES, **DISTINCT_PRODUCT_BRANDS}.items():
        assert alias == alias.lower().strip() and ingredient == ingredient.lower().strip()
        assert canonical_ingredient(ingredient) == ingredient, (alias, ingredient)


def test_alias_tables_are_disjoint_and_have_no_dead_entries():
    assert not set(BRAND_ALIASES) & set(SYNONYMS)
    assert not set(DISTINCT_PRODUCT_BRANDS) & set(ALIASES)
    # Critic nit 4: "lithium" -> lithium carbonate could never match (lithium is an ion word).
    assert "lithium" not in ALIASES
    assert [a for a in ALIASES if not _usable(a)] == []


# Critic blocker 1: a brand that names one product must not resolve to another product of the same
# ingredient (Viagra -> sildenafil -> the Revatio PAH label, with PAH dosing).
@pytest.mark.parametrize("brand,other", [
    ("viagra", "revatio"), ("zometa", "reclast"), ("proscar", "propecia"), ("exjade", "jadenu"),
    ("provera", "depo-provera"), ("lysteda", "cyklokapron"), ("medrol", "solu-medrol"), ("advil", "motrin"),
    ("aleve", "naprosyn"),
])
def test_distinct_product_brand_pairs_are_not_aliases(brand, other):
    assert brand in DISTINCT_PRODUCT_BRANDS and other in DISTINCT_PRODUCT_BRANDS
    assert brand not in ALIASES and other not in ALIASES


@pytest.mark.parametrize("q", [
    "what is the max viagra dose", "Viagra dosing", "VIAGRA and nitrates", "max dose of viagra",
])
def test_lowercase_viagra_does_not_resolve_to_a_revatio_only_corpus(q):
    n = DrugNormalizer(REAL_PAIRS + [("REVATIO", "SILDENAFIL CITRATE"), ("Reclast", "ZOLEDRONIC ACID")])
    assert "sildenafil" in n.ingredients
    assert keys(n, q) == []
    assert keys(n, "zometa dosing in renal impairment") == []
    assert keys(n, "revatio dosing") == ["revatio"]       # the corpus brand itself still works


# ---------------- unknown drugs and non-drug terms: never over-normalize ----------------
@pytest.mark.parametrize("q", [
    "What is the maximum daily dose of Zentrovix?",
    "Stop the drug within 30 days if rash appears",
    "Which anticoagulant labels mention bleeding?",
    "Results from animal studies in pregnancy",
    "a dash of salt",
    "Which statins mention myopathy?",
    "oral solution dosing for children",
    "hydrochloride salt form",
    "Is sodium restriction needed?",
    "monitor serum potassium and calcium",
    "risk of air embolism",
    "oxygen saturation dropped",
    "dextrose 5% infusion",
    "",
])
def test_non_drug_and_unknown_terms_find_nothing(norm, q):
    assert keys(norm, q) == []


@pytest.mark.parametrize("q,want", [
    ("Is sodium restriction needed with lisinopril?", ["lisinopril"]),
    ("Risk of air embolism with heparin", ["heparin"]),
    ("Does the label mention potassium levels with lisinopril?", ["lisinopril"]),
    ("nitrous oxide and vitamin B12", ["nitrous oxide"]),
    ("sodium chloride injection compatibility", ["sodium chloride"]),
    ("metformine and metforminx", []),          # whole words only
])
def test_drug_next_to_non_drug_words(norm, q, want):
    assert keys(norm, q) == want


def test_deterministic_regardless_of_input_order():
    qs = ["Which of Farxiga, Entresto and lisinopril mention hypotension?", "Dyural kit", "Lupron vs Vabrinty",
          "Compare Lopressor and metoprolol tartrate", "Glucophage"]
    pairs = list(REAL_PAIRS)
    want = [norm_find(DrugNormalizer(pairs), q) for q in qs]
    for seed in range(5):
        random.Random(seed).shuffle(pairs)
        assert [norm_find(DrugNormalizer(pairs), q) for q in qs] == want


def norm_find(n, q):
    return [(m.key, m.kind, m.ingredients, m.start, m.end) for m in n.find(q)]


def test_normalize_a_single_name(norm):
    assert norm.normalize("Glucophage") == ("metformin",)
    assert norm.normalize("Lopressor") == ("metoprolol",)
    assert norm.normalize("ZITUVIMET") == ("sitagliptin", "metformin")
    assert norm.normalize("metoprolol tartrate") == ("metoprolol",)
    assert norm.normalize("Zentrovix") == ()


# ---------------- wiring: parse_query / retrieve on the fixture index ----------------
FIX = Path(__file__).parent / "fixtures" / "retrieval_labels.json"


@pytest.fixture(scope="module")
def idx(tmp_path_factory):
    from labellens.index import build_index
    d = tmp_path_factory.mktemp("norm")
    con = sqlite3.connect(d / "fx.db")
    con.executescript("""
    CREATE TABLE labels(set_id TEXT, version TEXT, effective_time TEXT, brand TEXT, generic TEXT,
                        rx_otc TEXT, hash TEXT, PRIMARY KEY(set_id, version));
    CREATE TABLE sections(id TEXT PRIMARY KEY, set_id TEXT, version TEXT, loinc_code TEXT, title TEXT, text TEXT);
    CREATE TABLE tables(id TEXT PRIMARY KEY, section_id TEXT, html TEXT, rows_json TEXT);
    """)
    for L in json.loads(FIX.read_text()):
        con.execute("INSERT INTO labels VALUES (?,?,?,?,?,?,?)", (L["set_id"], L["version"], L["effective_time"],
                    L["brand"], L["generic"], "HUMAN PRESCRIPTION DRUG", "h"))
        for code, text in L["sections"].items():
            con.execute("INSERT INTO sections VALUES (?,?,?,?,?,?)",
                        (f"{L['set_id']}:{L['version']}:{code}", L["set_id"], L["version"], code, "T", text))
    # a label that is in the DB but was never indexed must not leak into the dictionary
    con.execute("INSERT INTO labels VALUES ('not-indexed','1','20240101','GHOSTRA','GHOSTINIB','x','h')")
    con.commit()
    con.close()
    return build_index(str(d / "fx.db"), d / "index")


def test_parse_query_exposes_mentions_and_ingredients(idx):
    from labellens.retrieve import parse_query
    p = parse_query("Which of WARFIX and atorvastatin calcium mention bleeding?", idx)
    assert p.drugs == ["warfix", "atorvastatin"]
    assert p.ingredients == ["warfarin", "atorvastatin"]
    assert [m.kind for m in p.mentions] == ["brand", "ingredient"]
    assert parse_query("WARFIX and warfarin sodium bleeding", idx).drugs == ["warfarin"]
    assert parse_query("Coumadin interaction with fluconazole", idx).drugs == ["warfarin"]
    assert parse_query("ghostinib or Ghostra?", idx).drugs == []


def test_dictionary_falls_back_to_chunk_names_without_a_db():
    from types import SimpleNamespace

    from labellens.retrieve import parse_query
    chunks = [SimpleNamespace(set_id="a", drug_names=["Lopressor", "METOPROLOL TARTRATE"]),
              SimpleNamespace(set_id="b", drug_names=["Air"])]
    fake = SimpleNamespace(chunks=chunks)
    assert parse_query("metoprolol tartrate and air embolism", fake).drugs == ["metoprolol"]
    assert parse_query("Lopressor", fake).drugs == ["lopressor"]


def test_alias_question_is_routed_like_its_ingredient(idx):
    from labellens.retrieve import retrieve, route_query, version_pairs
    q = "What changed in the Glucophage boxed warning since 2023?"
    f, info = route_query(q, idx)
    assert info["change"] is True and info["drugs"] == ["metformin"] and f.drug == ["metformin"]
    pairs = version_pairs(retrieve(q, k=6, index=idx))
    assert pairs and pairs[0]["set_id"] == "rt-metf"


def test_fanout_on_aliases_and_exact_brands(idx):
    from labellens.retrieve import retrieve
    out = retrieve("Which of Coumadin and Zocor mention bleeding in their Drug Interactions section?", k=8, index=idx)
    assert {c.set_id for c in out} == {"rt-warf", "rt-simva"}
    assert {c.scores.get("fanout_drug") for c in out} == {"warfarin", "simvastatin"}
    out = retrieve("Which of LIPIDFIX, SIMVAFIX and WARFIX mention bleeding in their Drug Interactions section?",
                   k=8, index=idx)
    assert {c.set_id for c in out} == {"rt-atorva", "rt-simva", "rt-warf"}
    assert {c.scores.get("fanout_drug") for c in out} == {"lipidfix", "simvafix", "warfix"}


def test_brand_plus_its_generic_is_one_drug_so_no_fanout(idx):
    from labellens.retrieve import retrieve
    out = retrieve("Which of WARFIX and warfarin mention bleeding?", k=8, index=idx)
    assert not any("fanout_drug" in c.scores for c in out)
