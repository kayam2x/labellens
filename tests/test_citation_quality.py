"""Citation-quality metric (docs/spec-eval-set-v2.md). Synthetic fixtures only: no models, no labels, no network."""
import json
import math

import pytest

from evals import citation_quality as C

EV = "Zorbex tablets are not recommended in patients with severe renal impairment. The maximum dose is 40 mg per day."


def sent(text, evidence=EV, **labels):
    d = {"sentence": text, "evidence": evidence}
    if labels:
        d["labels"] = labels
    return d


# ---- Wilson interval ------------------------------------------------------------------------------

def test_wilson_matches_reference_values():
    lo, hi = C.wilson(8, 10)                      # textbook: 0.4902 to 0.9433
    assert (round(lo, 4), round(hi, 4)) == (0.4902, 0.9433)
    lo, hi = C.wilson(50, 100)
    assert (round(lo, 4), round(hi, 4)) == (0.4038, 0.5962)


def test_wilson_stays_inside_zero_one_at_the_edges():
    lo, hi = C.wilson(0, 20)
    assert lo == 0.0 and 0.1 < hi < 0.2
    lo, hi = C.wilson(20, 20)
    assert hi == 1.0 and 0.8 < lo < 0.9


def test_wilson_empty_is_none():
    assert C.wilson(0, 0) is None


def test_wilson_rejects_impossible_counts():
    with pytest.raises(ValueError):
        C.wilson(5, 3)


# ---- per-sentence labels ---------------------------------------------------------------------------

def test_supported_sentence():
    r = C.label_sentence("The maximum dose is 40 mg per day.", EV)
    assert r == {"supported": True, "negation_mismatch": False, "unit_mismatch": False}


def test_negation_mismatch():
    r = C.label_sentence("Zorbex tablets are recommended in patients with severe renal impairment.", EV)
    assert r["negation_mismatch"] is True and r["supported"] is False and r["unit_mismatch"] is False


def test_negation_that_agrees_is_not_a_mismatch():
    r = C.label_sentence("Zorbex tablets are not recommended in patients with severe renal impairment.", EV)
    assert r["negation_mismatch"] is False and r["supported"] is True


@pytest.mark.parametrize("claim", ["The maximum dose is 40 mcg per day.", "The maximum dose is 80 mg per day.",
                                   "The maximum dose is 4 g per day."])
def test_unit_or_number_mismatch(claim):
    r = C.label_sentence(claim, EV)
    assert r["unit_mismatch"] is True and r["supported"] is False and r["negation_mismatch"] is False


def test_equivalent_units_are_not_a_mismatch():
    r = C.label_sentence("The maximum dose is 0.04 g per day.", EV)
    assert r["unit_mismatch"] is False and r["supported"] is True


def test_quantity_absent_from_the_source_is_unsupported_but_not_a_unit_mismatch():
    r = C.label_sentence("Zorbex tablets are stored at 25 degrees.", EV)
    assert r["supported"] is False and r["unit_mismatch"] is False and r["negation_mismatch"] is False


def test_direction_flip_is_not_counted_as_negation():
    ev = "Zorbex increases the plasma level of warfarin."
    r = C.label_sentence("Zorbex decreases the plasma level of warfarin.", ev)
    assert r["supported"] is False and r["negation_mismatch"] is False


def test_unrelated_sentence_is_unsupported():
    r = C.label_sentence("Quillavex is taken with breakfast.", EV)
    assert r["supported"] is False


def test_support_threshold_is_a_parameter():
    claim = "Zorbex tablets are not recommended in children with severe renal impairment."
    assert C.label_sentence(claim, EV, threshold=0.0)["supported"] is True
    assert C.label_sentence(claim, EV, threshold=0.99)["supported"] is False


# ---- records, human labels -----------------------------------------------------------------------------

def test_human_labels_override_auto_per_label():
    rec = {"id": "q1", "sentences": [sent("The maximum dose is 80 mg per day.",
                                          supported=True, unit_mismatch=False)]}
    out = C.score_record(rec)
    assert out["sentences"][0] == {"supported": True, "negation_mismatch": False, "unit_mismatch": False,
                                   "sources": {"supported": "human", "negation_mismatch": "auto",
                                               "unit_mismatch": "human"}}


def test_uncited_sentences_are_not_scored():
    rec = {"id": "q1", "sentences": [sent("The maximum dose is 40 mg per day."), {"sentence": "No cite.", "evidence": ""}]}
    assert len(C.score_record(rec)["sentences"]) == 1


def test_label_value_must_be_boolean():
    with pytest.raises(ValueError):
        C.score_record({"id": "q", "sentences": [sent("x", supported="yes")]})


def test_rows_to_records_maps_citations_to_chunk_text():
    row = {"id": "q1", "not_found": False,
           "retrieved": [{"n": 1, "chunk_id": "c1"}, {"n": 2, "chunk_id": "c2"}],
           "verification": [{"sentence": "A.", "cited": [2, 1]}, {"sentence": "B.", "cited": []},
                            {"sentence": "C.", "cited": [9]}]}
    recs = C.rows_to_records([row, {"id": "q2", "not_found": True, "retrieved": [], "verification": []}],
                             {"c1": "one", "c2": "two"}.__getitem__)
    assert [r["id"] for r in recs] == ["q1"]
    assert recs[0]["sentences"] == [{"sentence": "A.", "evidence": "two\none"},
                                    {"sentence": "C.", "evidence": ""}]


# ---- cluster bootstrap ------------------------------------------------------------------------------------

def test_cluster_bootstrap_is_deterministic_and_brackets_the_rate():
    clusters = [(1, 2), (2, 2), (0, 3), (3, 3), (1, 1)]          # (k, n) per question
    a = C.cluster_bootstrap(clusters, n_resamples=2000, seed=7)
    b = C.cluster_bootstrap(clusters, n_resamples=2000, seed=7)
    assert a == b
    rate = sum(k for k, _ in clusters) / sum(n for _, n in clusters)
    assert a[0] <= rate <= a[1]


def test_cluster_bootstrap_is_wider_than_wilson_for_correlated_sentences():
    # every question is all-or-nothing, so sentences are perfectly correlated within a question
    clusters = [(5, 5)] * 10 + [(0, 5)] * 10
    lo, hi = C.cluster_bootstrap(clusters, n_resamples=4000, seed=1)
    wlo, whi = C.wilson(50, 100)
    assert (hi - lo) > (whi - wlo)


def test_cluster_bootstrap_degenerate_cases():
    assert C.cluster_bootstrap([], n_resamples=100) is None
    assert C.cluster_bootstrap([(0, 0)], n_resamples=100) is None
    assert C.cluster_bootstrap([(4, 4), (2, 2)], n_resamples=500, seed=3) == (1.0, 1.0)


# ---- report --------------------------------------------------------------------------------------------------

def records():
    return [
        {"id": "q1", "sentences": [sent("The maximum dose is 40 mg per day."),
                                   sent("Zorbex tablets are recommended in patients with severe renal impairment.")]},
        {"id": "q2", "sentences": [sent("The maximum dose is 80 mg per day.")]},
        {"id": "q3", "sentences": [sent("The maximum dose is 40 mg per day.", supported=False)]},
        {"id": "q4", "sentences": [{"sentence": "uncited", "evidence": ""}]},
    ]


def test_report_counts_rates_and_intervals():
    rep = C.report(records(), n_resamples=500, seed=5)
    assert rep["n_questions"] == 4 and rep["n_questions_with_citations"] == 3 and rep["n_sentences"] == 4
    sup = rep["labels"]["supported"]
    assert (sup["k"], sup["n"]) == (1, 4) and sup["rate"] == 0.25
    assert sup["wilson95"] == list(C.wilson(1, 4))
    assert sup["cluster_bootstrap95"][0] <= 0.25 <= sup["cluster_bootstrap95"][1]
    lo = min(sup["wilson95"][0], sup["cluster_bootstrap95"][0])
    hi = max(sup["wilson95"][1], sup["cluster_bootstrap95"][1])
    assert sup["wider95"] == [lo, hi]
    assert (rep["labels"]["negation_mismatch"]["k"], rep["labels"]["unit_mismatch"]["k"]) == (1, 1)
    assert rep["label_sources"]["supported"] == {"auto": 3, "human": 1}
    assert rep["settings"]["support_threshold"] == 0.6 and rep["settings"]["bootstrap_seed"] == 5


def test_report_with_no_cited_sentences_has_no_rates():
    rep = C.report([{"id": "q", "sentences": []}], n_resamples=10)
    assert rep["n_sentences"] == 0 and rep["labels"]["supported"]["rate"] is None
    assert rep["labels"]["supported"]["wilson95"] is None


def test_report_is_json_serialisable_and_has_no_nan():
    text = json.dumps(C.report(records(), n_resamples=100), allow_nan=False)
    assert "NaN" not in text


# ---- CLI ---------------------------------------------------------------------------------------------------------

def test_cli_filters_to_the_test_split_and_writes_json(tmp_path):
    recs = tmp_path / "recs.jsonl"
    recs.write_text("".join(json.dumps(r) + "\n" for r in records()))
    eval_set = tmp_path / "set.jsonl"
    eval_set.write_text("".join(json.dumps({"id": i, "split": s}) + "\n"
                                for i, s in (("q1", "tune"), ("q2", "test"), ("q3", "test"), ("q4", "test"))))
    out = tmp_path / "out.json"
    assert C.main([str(recs), "--eval-set", str(eval_set), "--split", "test", "--out", str(out),
                   "--resamples", "200"]) == 0
    rep = json.loads(out.read_text())
    assert rep["n_questions"] == 3 and rep["split"] == "test" and rep["n_sentences"] == 2
    assert not math.isnan(rep["labels"]["supported"]["rate"])


def test_cli_unknown_question_id_is_an_error(tmp_path):
    recs = tmp_path / "recs.jsonl"
    recs.write_text(json.dumps({"id": "zzz", "sentences": []}) + "\n")
    eval_set = tmp_path / "set.jsonl"
    eval_set.write_text(json.dumps({"id": "q1", "split": "test"}) + "\n")
    assert C.main([str(recs), "--eval-set", str(eval_set), "--split", "test"]) == 1
