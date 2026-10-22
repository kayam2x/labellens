"""Eval harness tests. Offline: fixture DB, stand-in models, StubLLM."""
import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("LABELLENS_MODELS", "fake")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals import metrics as M  # noqa: E402
from evals.generate import generate  # noqa: E402
from evals.schema import GoldItem, load_golden, save_golden  # noqa: E402
from test_retrieve import make_db  # noqa: E402

G = [{"set_id": "a", "section": "x", "version": None}, {"set_id": "b", "section": "x", "version": None}]


def test_recall_mrr():
    res = [{"set_id": "z", "section": "x"}, {"set_id": "b", "section": "x"}, {"set_id": "a", "section": "x"}]
    assert M.recall_at_k(res, G, 2) == 0.5
    assert M.recall_at_k(res, G, 3) == 1.0
    assert M.reciprocal_rank(res, G) == 0.5
    assert M.reciprocal_rank([], G) == 0.0


def test_version_match_and_citation_precision():
    g = [{"set_id": "a", "section": "x", "version": "2"}]
    assert not M.is_relevant({"set_id": "a", "section": "x", "version": "1"}, g)
    assert M.is_relevant({"set_id": "a", "section": "x", "version": 2}, g)
    cites = [{"set_id": "a", "section": "x"}, {"set_id": "q", "section": "x"}]
    assert M.citation_precision(cites, G) == 0.5
    assert M.citation_precision([], G) is None


def test_abstention_percentile_threshold():
    assert M.abstention_correct(True, False) and not M.abstention_correct(True, True)
    assert M.percentile([1, 2, 3, 4], 50) == 2.5
    assert M.percentile(list(range(101)), 95) == 95
    t, acc = M.best_threshold([0.9, 0.8, 0.7], [0.1, 0.2])
    assert 0.2 < t < 0.7 and acc == 1.0


def test_schema_validation(tmp_path):
    with pytest.raises(ValueError):
        GoldItem("x", "G5", "q?", answerable=False, gold=G).validate()
    with pytest.raises(ValueError):
        GoldItem("x", "G1", "q?").validate()
    p = tmp_path / "g.jsonl"
    save_golden([GoldItem("g1", "G1", "q?", gold=G[:1])], p)
    assert load_golden(p)[0].gold == G[:1]


@pytest.fixture(scope="module")
def fxdb(tmp_path_factory):
    d = tmp_path_factory.mktemp("ev")
    return make_db(d / "fx.db"), d


def test_generate_covers_all_categories(fxdb):
    db, _ = fxdb
    items = generate(str(db), total=30)
    cats = {i.category for i in items}
    assert cats == {"G1", "G2", "G3", "G4", "G5"}
    assert all(i.validate() for i in items)
    assert len({i.id for i in items}) == len(items)
    g4 = [i for i in items if i.category == "G4"]
    assert all(len({g["version"] for g in i.gold}) == 2 for i in g4 if len(i.gold) == 2)
    assert generate(str(db), total=30) == items  # deterministic


def test_run_end_to_end(fxdb):
    from labellens.index import build_index
    from evals.run import gate, render_md, run
    db, d = fxdb
    build_index(str(db), d / "index")
    save_golden(generate(str(db), total=30), d / "golden.jsonl")
    def fake_judge(messages):
        c = messages[0]["content"]
        return json.dumps({"claims": ["The label states a fact here."]} if "Break the ANSWER" in c
                          else {"verdicts": [{"supported": True}]})
    res = run(str(d / "golden.jsonl"), k=8, index_dir=str(d / "index"), llm="stub", judge_chat=fake_judge)
    assert res["schema_version"] == 2
    systems = [r["system"] for r in res["rows"]]
    assert systems[:4] == ["dense", "bm25", "hybrid", "hybrid_rerank"] and len(systems) == 5
    assert all(0 <= r["recall_at_8"] <= 1 for r in res["rows"])
    if res["judge"]:
        assert res["rows"][4]["faithfulness"] == 1.0
    assert json.loads(json.dumps(res, default=str))["rows"]
    assert set(res["retrieval"]) == {"dense", "bm25", "hybrid", "hybrid_rerank"}
    for r in res["retrieval"].values():
        assert 0 <= r["recall@k"] <= 1 and r["p95_ms"] >= r["p50_ms"]
    assert res["answers"]["abstention_accuracy"] is not None
    md = render_md(res)
    assert "hybrid_rerank" in md and "Abstention accuracy" in md
    (d / "base.json").write_text(json.dumps(res, default=str))
    assert gate(res, str(d / "base.json")) == []
    worse = json.loads(json.dumps(res, default=str))
    worse["retrieval"]["hybrid_rerank"]["recall@k"] = res["retrieval"]["hybrid_rerank"]["recall@k"] + 0.5
    (d / "base2.json").write_text(json.dumps(worse))
    assert gate(res, str(d / "base2.json"))


def test_section_diff_requires_substantive_change():
    from evals.generate import g4_hint, section_diff
    old = "Take one tablet daily with food and water. Do not crush or chew the tablets ever."
    # case/spacing/punctuation only -> no change
    assert section_diff(old, old.upper().replace(".", " ;")) == ([], [])
    # short added sentence (< 8 words) -> not substantive
    assert section_diff(old, old + " Store below 25 C.") == ([], [])
    new = old + " Patients with severe renal impairment should not take this medicine at all."
    added, removed = section_diff(old, new)
    assert added and not removed
    hint = g4_hint(added, removed, old, new)
    assert hint.startswith("Patients with severe renal")


def test_g4_items_have_hint_only_in_changed_text(fxdb):
    from evals.generate import G4_MIN_WORDS, in_text, load, validate
    db, _ = fxdb
    items = [i for i in generate(str(db), total=30) if i.category == "G4"]
    kept, _ = validate(items, str(db))
    _, secs, _ = load(str(db))
    for it in kept:
        a, b = it.gold
        ta, tb = secs[(a["set_id"], a["version"])][a["section"]], secs[(b["set_id"], b["version"])][b["section"]]
        assert len(it.answer_hint.split()) >= G4_MIN_WORDS
        assert in_text(it.answer_hint, ta) != in_text(it.answer_hint, tb)


def test_validate_rejects_case_only_g4_hint(fxdb):
    from evals.generate import validate
    db, _ = fxdb
    items = [i for i in generate(str(db), total=30) if i.category == "G4"]
    if not items:
        pytest.skip("fixture has no G4 changes")
    bad = GoldItem(**{**items[0].__dict__, "id": "g4-bad", "answer_hint": "short hint"})
    kept, dropped = validate([bad], str(db))
    assert not kept and dropped


def test_judge_faithfulness_with_fake_chat():
    from evals import judge as J

    def chat(messages):
        c = messages[0]["content"]
        if "Break the ANSWER" in c:
            assert "[1]" not in c.split("ANSWER:")[1]  # citation markers stripped
            return json.dumps({"claims": ["Drug X causes severe liver injury.", "Drug X cures baldness quickly."]})
        return json.dumps({"verdicts": [{"claim": "a", "supported": True}, {"claim": "b", "supported": False}]})
    rows = [{"question": "q?", "answer": "Drug X causes severe liver injury [1]. It cures baldness [1].",
             "abstained": False, "cited_contexts": ["Drug X can cause severe liver injury."]},
            {"question": "q2?", "answer": "x", "abstained": True, "cited_contexts": []}]
    agg = J.eval_judge(rows, chat)
    assert agg["faithfulness"] == 0.5 and agg["n_answers"] == 1 and agg["n_claims"] == 2
    assert rows[0]["judge"]["claims"][1]["supported"] is False
    assert J.judge_claims(chat, ["a b c"], []) == [False]  # no cited context -> unsupported
    assert J._json("noise {\"claims\": [\"a b c\"]} tail") == {"claims": ["a b c"]}


def test_review_sample(fxdb, tmp_path):
    from evals.review import main as review
    db, _ = fxdb
    g = tmp_path / "g.jsonl"
    save_golden(generate(str(db), total=30), g)
    out = tmp_path / "r.md"
    review(["--golden", str(g), "--db", str(db), "--out", str(out), "--n", "10"])
    md = out.read_text()
    assert md.count("\n## ") == 10 and "**Answer hint:**" in md and "**Gold:**" in md


def test_tune_replay_applies_new_gates():
    from evals.tune import replay
    base = {"retrieved": [{"section": "34084-4", "score": 1.0}], "top_score": 1.0, "not_found": False,
            "raw_answer": "Take it daily [1].",
            "verification": [{"sentence": "Take it daily.", "cited": [1], "score": 0.9}]}
    assert replay({**base, "question": "What is the dose of X?"}, None, 0.6, 0.5)[0] is False
    # boxed-warning question citing a non-boxed section -> section_mismatch refusal
    assert replay({**base, "question": "What is the boxed warning for X?"}, None, 0.6, 0.5)[0] is True
    # NOT_FOUND anywhere in the output is a refusal
    assert replay({**base, "question": "dose?", "raw_answer": "Take it daily [1]. NOT_FOUND"}, None, 0.6, 0.5)[0] is True



def test_tune_split_ids_come_from_full_planned_sample(monkeypatch):
    # A partial collection must keep each question in the half the full plan assigned it to.
    import types
    import evals.tune as T
    items = [types.SimpleNamespace(id=f"{c.lower()}-{n:04d}", category=c) for c in ("G1", "G5") for n in range(10)]
    monkeypatch.setattr(T, "load_golden", lambda path: items)
    tune_ids, test_ids = T.split_ids("unused", per_cat=10)
    assert len(tune_ids) == len(test_ids) == 10 and not tune_ids & test_ids
    collected = [{"id": i} for i in sorted(test_ids)[:4]]          # only part of the test half finished
    naive_tune, _ = T.split([dict(r, category=r["id"][:2].upper()) for r in collected])
    assert {r["id"] for r in naive_tune} & test_ids                 # re-splitting the subset would leak
    assert all(r["id"] in test_ids for r in collected)
