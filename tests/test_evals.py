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
    res = run(str(d / "golden.jsonl"), k=8, index_dir=str(d / "index"), llm="stub")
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
