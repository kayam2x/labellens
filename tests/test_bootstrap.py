"""Bootstrap CI helper, checked against the existing 100-question sample (no models)."""
import json
import os
from pathlib import Path

import pytest

import evals.tune as T
from evals.bootstrap import DEFAULTS, bootstrap_ci, outcomes

RAW = Path(T.RAW)
DB = Path(os.getenv("LABELLENS_DB", str(T.ROOT.parent / "data" / "labellens.db")))  # same path as tune.py's ScopeGate.from_db
pytestmark = pytest.mark.skipif(not RAW.exists(), reason="answers_raw.jsonl missing")


@pytest.fixture(scope="module")
def rows():
    return T.read_rows(RAW)


@pytest.fixture(scope="module")
def ids(rows):
    return [r["id"] for r in rows]


def test_point_estimates_match_tune_score(rows, ids):
    ci = bootstrap_ci(rows, ids, n_resamples=500)
    s = T.score(rows, *DEFAULTS)
    assert ci["balanced_accuracy"]["point"] == pytest.approx(s["balanced_accuracy"])
    assert ci["answer_rate_answerable"]["point"] == pytest.approx(s["answer_rate_answerable"])
    assert ci["refusal_rate_unanswerable"]["point"] == pytest.approx(s["refusal_rate_g5"])
    assert ci["citation_precision"]["point"] == pytest.approx(s["citation_precision"])
    assert ci["citation_precision"]["n"] == s["n_answered"]


@pytest.mark.skipif(not DB.exists(), reason="needs the label database; the saved number was computed with it")
def test_test_half_matches_saved_defaults_number(rows):
    tune_ids, test_ids = T.split_ids(str(T.ROOT / "golden.jsonl"), 10)
    saved = json.loads((T.ROOT / "tune_results.json").read_text())["test_defaults"]
    ci = bootstrap_ci(rows, sorted(test_ids), n_resamples=500)
    assert ci["balanced_accuracy"]["point"] == pytest.approx(saved["balanced_accuracy"])


def test_interval_is_sane_and_deterministic(rows, ids):
    a = bootstrap_ci(rows, ids, n_resamples=2000)
    b = bootstrap_ci(rows, ids, n_resamples=2000)
    assert a == b                                               # fixed seed
    assert bootstrap_ci(rows, ids, n_resamples=2000, seed=1) != a
    for k in ("balanced_accuracy", "answer_rate_answerable", "refusal_rate_unanswerable", "citation_precision"):
        m = a[k]
        assert 0 <= m["lo"] <= m["point"] <= m["hi"] <= 1 or m["n"] == 0


def test_default_is_ten_thousand_resamples(rows, ids):
    assert bootstrap_ci(rows, ids)["n_resamples"] == 10_000


def test_smaller_sample_gives_wider_interval(rows, ids):
    full = bootstrap_ci(rows, ids, n_resamples=3000)["balanced_accuracy"]
    half = bootstrap_ci(rows, ids[::2], n_resamples=3000)["balanced_accuracy"]
    assert (half["hi"] - half["lo"]) > (full["hi"] - full["lo"])


def test_strata_are_resampled_separately(rows, ids):
    # With only unanswerable ids there is no answerable stratum, so there is no balanced accuracy;
    # the refusal rate is still reported over exactly those questions.
    g5 = [r["id"] for r in rows if not r["answerable"]]
    ci = bootstrap_ci(rows, g5, n_resamples=500)
    assert ci["balanced_accuracy"]["point"] is None            # no answerable stratum -> no balanced accuracy
    assert ci["refusal_rate_unanswerable"]["n"] == len(g5)


def test_citation_precision_uses_answered_questions_only(rows, ids):
    n_answered = sum(1 for a, ab, cp in outcomes(rows, ids) if a and not ab and cp is not None)
    assert bootstrap_ci(rows, ids, n_resamples=200)["citation_precision"]["n"] == n_answered
    refused_only = [r["id"] for r in rows if not r["answerable"]]
    assert bootstrap_ci(rows, refused_only, n_resamples=200)["citation_precision"]["point"] is None


def test_unknown_id_and_duplicates(rows, ids):
    with pytest.raises(KeyError):
        bootstrap_ci(rows, ids + ["nope"], n_resamples=10)
    assert bootstrap_ci(rows, ids + ids[:5], n_resamples=100)["n_questions"] == len(ids)
