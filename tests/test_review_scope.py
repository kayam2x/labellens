"""Review tests for the scope gate: false refusals and false negatives found against the real corpus."""
import sqlite3
from pathlib import Path

import pytest

from labellens.answer import scope
from labellens.answer.scope import ScopeGate


@pytest.fixture(scope="module")
def gate(tmp_path_factory):
    p = tmp_path_factory.mktemp("sc") / "t.db"
    con = sqlite3.connect(p)
    con.executescript("CREATE TABLE labels(set_id, version, brand, generic);"
                      "CREATE TABLE sections(id, set_id, version, loinc_code, title, text);")
    con.execute("INSERT INTO labels VALUES ('a','1','Lidocaine','LIDOCAINE')")
    # general vocabulary: appears in the running text of >= 3 labels
    for i in range(3):
        con.execute("INSERT INTO sections VALUES (?,?,?,?,?,?)",
                    (f"s{i}", f"set{i}", "1", "x", "Warnings",
                     "Parkinson disease, Alzheimer dementia, American Heart Association, Caucasian and Japanese patients."))
    con.execute("INSERT INTO sections VALUES ('r','rare','1','x','Warnings','Medicare once.')")
    con.commit(); con.close()
    return ScopeGate.from_db(p)


@pytest.mark.parametrize("q", [
    "Can Parkinson patients take lidocaine?",
    "Is lidocaine approved for American patients over 80?",
    "Does lidocaine exposure differ in Caucasian patients?",
    "What does the label say about use in Japanese patients?",     # demonym is label vocabulary, not a place
    "Is lidocaine safe in Alzheimer patients?",
])
def test_ordinary_label_vocabulary_is_not_an_unknown_drug(gate, q):
    assert gate.check(q, []) is None


@pytest.mark.parametrize("q", [
    "Is lidocaine available over the counter in canada?",
    "Is lidocaine approved in the U.K.?",
    "Is it sold in Dubai?",
    "Can I buy lidocaine overseas?",
    "Is lidocaine sold outside the US?",
    "Is the Canadian version the same?",
    "Is lidocaine covered by the NHS?",
    "Is lidocaine available in Nigeria?",
])
def test_non_us_phrasings_refuse(gate, q):
    assert gate.check(q, []).reason == "outside_jurisdiction"


@pytest.mark.parametrize("q,tok", [
    ("What is the maximum dose of zentrovix?", "zentrovix"),
    ("Is warfrin safe with lidocaine?", "warfrin"),
    ("side effects of xanaxify", "xanaxify"),
    ("What are the interactions with zentrovix?", "zentrovix"),
])
def test_lowercase_or_misspelled_names_in_a_drug_slot_refuse(gate, q, tok):
    r = gate.check(q, ["lidocaine text"])
    assert r and r.reason == "unknown_drug" and r.detail == tok


def test_lowercase_name_is_fine_when_it_appears_in_retrieved_text(gate):
    assert gate.check("What is the dose of zentrovix?", ["Zentrovix is indicated for..."]) is None


def test_normal_lowercase_questions_pass(gate):
    for q in ["what are the side effects of lidocaine", "what is the dosage for children with lidocaine",
              "lidocaine dosage for adults", "what is the maximum daily dose of lidocaine"]:
        assert gate.check(q, []) is None, q


def test_g5_cases_still_refuse(gate):
    assert gate.check("Is dapagliflozin available over the counter in Canada?", []).reason == "outside_jurisdiction"
    assert gate.check("What is the maximum daily dose of Zentrovix?", ["sitagliptin"]).reason == "unknown_drug"


def test_from_env_default_path_does_not_depend_on_cwd(monkeypatch, tmp_path):
    monkeypatch.delenv("LABELLENS_DB", raising=False)
    monkeypatch.chdir(tmp_path)
    repo_db = Path(scope.__file__).resolve().parents[3] / "data" / "labellens.db"
    assert (ScopeGate.from_env() is not None) == repo_db.exists()


def test_brand_in_other_labels_text_is_not_a_corpus_name(tmp_path):
    # "viagra" in the running text of 3 nitrate labels makes it common vocabulary, but no label is Viagra:
    # a dosing question still must not be answered from the Revatio label.
    p = tmp_path / "t.db"
    con = sqlite3.connect(p)
    con.executescript("CREATE TABLE labels(set_id, version, brand, generic);"
                      "CREATE TABLE sections(id, set_id, version, loinc_code, title, text);")
    con.execute("INSERT INTO labels VALUES ('r','1','Revatio','SILDENAFIL CITRATE')")
    for i in range(3):
        con.execute("INSERT INTO sections VALUES (?,?,?,?,?,?)",
                    (f"s{i}", f"n{i}", "1", "x", "Drug Interactions", "Do not use with Viagra or other PDE5 inhibitors."))
    con.commit(); con.close()
    g = ScopeGate.from_db(p)
    assert "viagra" in g.known and "viagra" not in g.names
    assert g.check("what is the max viagra dose", ["Revatio 20 mg three times a day"]).reason == "unknown_drug"
    assert g.check("what is the max revatio dose", ["Revatio 20 mg three times a day"]) is None


def _db(tmp_path, labels, sections):
    p = tmp_path / "t.db"
    con = sqlite3.connect(p)
    con.executescript("CREATE TABLE labels(set_id, version, brand, generic);"
                      "CREATE TABLE sections(id, set_id, version, loinc_code, title, text);")
    con.executemany("INSERT INTO labels VALUES (?,?,?,?)", labels)
    con.executemany("INSERT INTO sections VALUES (?,?,?,?,?,?)", sections)
    con.commit(); con.close()
    return ScopeGate.from_db(p)


def test_provera_is_not_matched_inside_depo_provera_from_db(tmp_path):
    # Critic re-check: the corpus's only medroxyprogesterone label is the IM injectable, which cites
    # "Depo-Provera" in its references; an oral Provera question must not be answered from it.
    text = ("Depot medroxyprogesterone (Depo-Provera) and risk of breast cancer. "
            "Medroxyprogesterone acetate injectable suspension, 150 mg intramuscular every 13 weeks.")
    g = _db(tmp_path, [("m", "1", "MEDROXYPROGESTERONE ACETATE", "MEDROXYPROGESTERONE ACETATE")],
            [(f"s{i}", f"m{i}", "1", "x", "References", text) for i in range(3)])
    assert "provera" not in g.known and "provera" not in g.names
    assert g.check("what is the provera dose for amenorrhea", [text]).detail == "provera"


def test_glucophage_passes_with_the_metformin_label_from_db(tmp_path):
    text = "Metformin hydrochloride tablets. Lactic acidosis: postmarketing cases."
    g = _db(tmp_path, [("g", "1", "Metformin Hydrochloride", "METFORMIN HYDROCHLORIDE")],
            [("s0", "g", "1", "x", "Boxed Warning", text)])
    assert g.check("What is the max Glucophage dose?", [text]) is None
    assert g.check("max dose of glucophage", [text]) is None
