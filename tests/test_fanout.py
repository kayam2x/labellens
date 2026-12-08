"""Per-drug fan-out for cross-drug questions. Hermetic: fake embedder/reranker, tiny fixture index."""
import json
import os
import sqlite3
from pathlib import Path

import pytest

os.environ["LABELLENS_MODELS"] = "fake"

from labellens.answer.chunks import Chunk  # noqa: E402
from labellens.answer.prompt import SYSTEM, build_messages, format_sources, is_multi_drug  # noqa: E402
from labellens.index import build_index  # noqa: E402
from labellens.retrieve import Filters, core, retrieve  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "retrieval_labels.json"
Q3 = "Which of atorvastatin, simvastatin and warfarin mention bleeding in their Drug Interactions section?"
SETS = {"atorvastatin": "rt-atorva", "simvastatin": "rt-simva", "warfarin": "rt-warf"}


@pytest.fixture(scope="module")
def idx(tmp_path_factory):
    d = tmp_path_factory.mktemp("fan")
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
    con.commit()
    con.close()
    return build_index(str(d / "fx.db"), d / "index")


def _sig(chunks):
    return [(c.chunk_id, round(c.score, 9), sorted(c.scores)) for c in chunks]


def test_every_named_drug_is_represented_in_drug_order(idx):
    out = retrieve(Q3, k=8, index=idx)
    assert len(out) <= 8
    assert {c.set_id for c in out} == set(SETS.values())
    # round-robin in question order: the first chunk of each drug leads, in that order
    assert [c.set_id for c in out[:3]] == [SETS["atorvastatin"], SETS["simvastatin"], SETS["warfarin"]]
    assert all("fanout_drug" in c.scores for c in out)


def test_k_per_drug(idx, monkeypatch):
    seen = []
    real = core.retrieve

    def spy(query, filters=None, k=core.TOP_K, **kw):
        seen.append((filters.drug if isinstance(filters, Filters) else None,
                     bool(filters is not None and filters.section), k, kw.get("auto_route")))
        return real(query, filters, k, **kw)
    monkeypatch.setattr(core, "retrieve", spy)
    q = "Which of atorvastatin, simvastatin and warfarin mention bleeding?"   # no section named
    retrieve(q, k=8, index=idx)
    named = [(d.split()[0].lower(), k) for d, _, k, _ in seen if d]   # canonical names are upper-case
    assert named == [("atorvastatin", 3), ("simvastatin", 3), ("warfarin", 3)]
    assert all(a is False for d, _, _, a in seen if d)   # per-drug calls never re-route or re-fan-out
    seen.clear()
    retrieve("Which of atorvastatin and warfarin mention bleeding?", k=8, index=idx)
    assert [k for d, _, k, _ in seen if d] == [4, 4]
    seen.clear()
    retrieve(q, k=3, index=idx)   # minimum of 2 per drug, result still capped at k
    assert [k for d, _, k, _ in seen if d] == [2, 2, 2]
    seen.clear()
    retrieve(Q3, k=8, index=idx)   # a named section is searched first for each drug
    assert [sec for d, sec, _, _ in seen if d][0] is True


def test_single_drug_and_no_drug_unchanged(idx, monkeypatch):
    qs = ["What is the boxed warning for warfarin?", "bleeding risk with anticoagulants"]
    with_fan = [_sig(retrieve(q, k=8, index=idx)) for q in qs]
    monkeypatch.setattr(core, "FANOUT", False)
    without = [_sig(retrieve(q, k=8, index=idx)) for q in qs]
    assert with_fan == without
    assert not any("fanout_drug" in c.scores for c in retrieve(qs[0], k=8, index=idx))


def test_explicit_filters_and_kill_switch_bypass_fanout(idx, monkeypatch):
    out = retrieve(Q3, filters=Filters(section="drug interactions"), k=8, index=idx)
    assert not any("fanout_drug" in c.scores for c in out)
    monkeypatch.setattr(core, "FANOUT", False)
    assert not any("fanout_drug" in c.scores for c in retrieve(Q3, k=8, index=idx))


def test_two_drug_names_without_comparison_wording_not_fanned_out(idx):
    out = retrieve("Does the warfarin label warn about atorvastatin bleeding?", k=8, index=idx)
    assert not any("fanout_drug" in c.scores for c in out)


def test_unknown_drug_is_ignored_known_pair_still_fans_out(idx):
    out = retrieve("Which of atorvastatin, warfarin and zentrovix mention bleeding?", k=8, index=idx)
    assert {c.set_id for c in out} == {SETS["atorvastatin"], SETS["warfarin"]}


def _chunks():
    return [Chunk(text="a", set_id="s1", section="34073-7", drug_names=["ATORVASTATIN CALCIUM", "LIPIDFIX"]),
            Chunk(text="b", set_id="s2", section="34073-7", drug_names=["WARFARIN SODIUM", "WARFIX"]),
            Chunk(text="c", set_id="s1", section="34068-7", drug_names=["ATORVASTATIN CALCIUM", "LIPIDFIX"])]


def test_prompt_multi_drug_groups_and_keeps_numbering():
    q = "Which of atorvastatin and warfarin mention bleeding?"
    chunks = _chunks()
    assert is_multi_drug(q, chunks)
    msgs = build_messages(q, chunks)
    assert msgs[0]["content"].startswith(SYSTEM) and "drug by drug" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "[1] drug=ATORVASTATIN CALCIUM set_id=s1" in user
    assert "[2] drug=WARFARIN SODIUM set_id=s2" in user
    assert "[3] drug=ATORVASTATIN CALCIUM set_id=s1" in user   # order and numbers untouched
    assert user.index("[1]") < user.index("[2]") < user.index("[3]")


def test_prompt_other_questions_byte_identical():
    chunks = _chunks()
    for q in ("What does the warfarin label say about bleeding?",            # one drug
              "Which section of the atorvastatin label covers interactions?",  # cue but one drug
              "Compare dosing in general."):                                  # cue, no drug
        assert not is_multi_drug(q, chunks)
        msgs = build_messages(q, chunks)
        assert msgs[0]["content"] == SYSTEM
        assert msgs[1]["content"] == (f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {q}\n"
                                      "Answer (with [n] citations):")
        assert "drug=" not in msgs[1]["content"]
