"""Citation-quality metric (docs/spec-eval-set-v2.md). Synthetic fixtures only: no models, no labels, no network."""
import json
import math
from pathlib import Path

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


def test_uncited_sentences_are_counted_not_silently_dropped():
    rec = {"id": "q1", "sentences": [sent("The maximum dose is 40 mg per day."), {"sentence": "No cite.", "evidence": ""}]}
    out = C.score_record(rec)
    assert len(out["sentences"]) == 1            # only the cited one gets labels
    assert out["n_uncited"] == 1 and out["n_dangling_only"] == 0 and out["skipped_no_evidence"] == 0


def test_every_claim_sentence_lands_in_exactly_one_bucket():
    rec = {"id": "q", "sentences": [
        {**sent("The maximum dose is 40 mg per day."), "cited": [1]},
        {"sentence": "uncited", "evidence": "", "cited": []},
        {"sentence": "dangling only", "evidence": "", "cited": [], "dangling": [9]},
        {"sentence": "valid ref, blank text", "evidence": "  ", "cited": [2]},
        {**sent("Zorbex tablets are not recommended in patients with severe renal impairment."), "cited": [1], "dangling": [7, 8]},
    ]}
    o = C.score_record(rec)
    assert (len(o["sentences"]), o["n_uncited"], o["n_dangling_only"], o["skipped_no_evidence"]) == (2, 1, 1, 1)
    assert o["n_dangling_refs"] == 3 and o["n_sentences_with_dangling"] == 2


def test_narrowed_sources_are_counted():
    rec = {"id": "q", "sentences": [{**sent("The maximum dose is 40 mg per day."), "cited": [1, 2], "dropped_sources": [2]},
                                    {**sent("The maximum dose is 40 mg per day."), "cited": [1, 2, 3], "dropped_sources": [2, 3]}]}
    o = C.score_record(rec)
    assert o["n_sources_narrowed"] == 3 and o["n_sentences_narrowed"] == 2


def test_label_value_must_be_boolean():
    with pytest.raises(ValueError):
        C.score_record({"id": "q", "sentences": [sent("x", supported="yes")]})


RAW = ("Zorbex is taken once daily [1]. The dose is five milligrams [2][9]. Zorbex may cause drowsiness [9]. "
       "Patients should rest. Warfarin: not mentioned in the sources.\n\nThe tablet is white.")


def answer_row(**kw):
    row = {"id": "q1", "not_found": False, "raw_answer": RAW,
           "retrieved": [{"n": 1, "chunk_id": "c1"}, {"n": 2, "chunk_id": "c2"}],
           "verification": [
               {"sentence": "Zorbex is taken once daily.", "cited": [1], "supported": True},
               {"sentence": "The dose is five milligrams.", "cited": [2], "supported": True},
               {"sentence": "Zorbex may cause drowsiness.", "cited": [], "supported": False},
               {"sentence": "Patients should rest.", "cited": [], "supported": False},
               {"sentence": "The tablet is white.", "cited": [], "supported": False}]}
    row.update(kw)
    return row


def test_rows_to_records_reads_the_raw_answer_so_nothing_is_hidden():
    recs = C.rows_to_records([answer_row(), {"id": "q2", "not_found": True, "retrieved": [], "verification": []}],
                             {"c1": "one", "c2": "two"}.__getitem__)
    assert [r["id"] for r in recs] == ["q1"]
    r = recs[0]
    assert r["raw_answer_parsed"] is True and r["n_gap_statements"] == 1
    by = {s["sentence"]: s for s in r["sentences"]}
    assert len(r["sentences"]) == 5               # the gap statement is not a claim; the other 5 all appear
    # "Patients should rest." has no marker of its own and inherits [9] from the sentence above (verify does the same)
    assert [x["dangling"] for x in r["sentences"]] == [[], [9], [9], [9], []]
    assert by["Zorbex is taken once daily."] == {"sentence": "Zorbex is taken once daily.", "evidence": "one",
                                                 "cited": [1], "dangling": [], "dropped_sources": []}
    # [2][9]: 9 does not exist. The model's valid citation is kept; the dangling one is recorded, not dropped
    s2 = by["The dose is five milligrams."]
    assert (s2["evidence"], s2["cited"], s2["dangling"]) == ("two", [2], [9])
    # only dangling -> no evidence, but flagged, and the verifier stored cited=[]
    s3 = by["Zorbex may cause drowsiness."]
    assert (s3["evidence"], s3["cited"], s3["dangling"]) == ("", [], [9])
    assert by["The tablet is white."]["dangling"] == [] and by["The tablet is white."]["cited"] == []


def test_rows_to_records_counts_sources_the_verifier_narrowed_away():
    raw = "Zorbex is taken once daily [1][2]."
    row = answer_row(raw_answer=raw, verification=[{"sentence": "Zorbex is taken once daily.", "cited": [1], "supported": True}])
    s = C.rows_to_records([row], {"c1": "one", "c2": "two"}.__getitem__)[0]["sentences"][0]
    assert s["cited"] == [1, 2] and s["evidence"] == "one\ntwo" and s["dropped_sources"] == [2]


def test_rows_to_records_without_raw_answer_falls_back_and_says_so():
    row = {"id": "q1", "not_found": False, "retrieved": [{"n": 1, "chunk_id": "c1"}],
           "verification": [{"sentence": "A.", "cited": [1]}, {"sentence": "B.", "cited": []}]}
    r = C.rows_to_records([row], {"c1": "one"}.__getitem__)[0]
    assert r["raw_answer_parsed"] is False
    assert [(s["sentence"], s["evidence"]) for s in r["sentences"]] == [("A.", "one"), ("B.", "")]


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


# ---- review fixes: uncited / dangling reporting, all_claims, polarity gate, frozen constant ---------------------

def test_report_shows_every_bucket_next_to_the_intervals():
    recs = [{"id": "q1", "sentences": [
                {**sent("The maximum dose is 40 mg per day."), "cited": [1]},
                {"sentence": "uncited claim", "evidence": "", "cited": []},
                {"sentence": "dangling claim", "evidence": "", "cited": [], "dangling": [9]},
                {**sent("The maximum dose is 40 mg per day."), "cited": [1, 2], "dangling": [8], "dropped_sources": [2]}]},
            {"id": "q2", "sentences": [{"sentence": "valid ref, no text", "evidence": "", "cited": [3]}],
             "n_gap_statements": 2, "raw_answer_parsed": True},
            {"id": "q3", "sentences": [], "raw_answer_parsed": False}]
    rep = C.report(recs, n_resamples=50)
    assert rep["n_sentences"] == 2                       # scored (cited, with evidence)
    assert rep["n_uncited_sentences"] == 1
    assert rep["n_dangling_only_sentences"] == 1
    assert rep["n_dangling_citations"] == 2 and rep["n_sentences_with_dangling"] == 2
    assert rep["n_sources_narrowed"] == 1 and rep["n_sentences_narrowed"] == 1
    assert rep["n_skipped_no_evidence"] == 1
    assert rep["n_gap_statements"] == 2
    assert rep["n_records_without_raw_answer"] == 1
    assert rep["n_claim_sentences"] == 5


def test_all_claims_counts_uncited_and_dangling_as_unsupported():
    recs = [{"id": "q1", "sentences": [
        sent("The maximum dose is 40 mg per day."),
        sent("The maximum dose is 40 mg per day."),
        {"sentence": "uncited claim", "evidence": ""},
        {"sentence": "dangling claim", "evidence": "", "dangling": [9]}]}]
    rep = C.report(recs, n_resamples=200)
    assert (rep["labels"]["supported"]["k"], rep["labels"]["supported"]["n"]) == (2, 2)
    ac = rep["all_claims"]["supported"]
    assert (ac["k"], ac["n"]) == (2, 4) and ac["rate"] == 0.5
    assert ac["wilson95"] == list(C.wilson(2, 4))
    assert set(rep["all_claims"]) == {"n_claims", "supported"}     # mismatch labels cannot be judged on uncited text
    assert rep["all_claims"]["n_claims"] == 4


def test_all_claims_also_counts_blank_evidence_as_unsupported():
    recs = [{"id": "q", "sentences": [sent("The maximum dose is 40 mg per day."),
                                      {"sentence": "valid ref, no text", "evidence": "", "cited": [3]}]}]
    ac = C.report(recs, n_resamples=50)["all_claims"]["supported"]
    assert (ac["k"], ac["n"]) == (1, 2)


def test_all_claims_is_never_higher_than_the_cited_only_rate():
    rep = C.report(records(), n_resamples=100)
    assert rep["all_claims"]["supported"]["rate"] <= rep["labels"]["supported"]["rate"]


def test_negation_overlap_constant_is_frozen_in_code_and_spec():
    assert C.NEG_MIN_OVERLAP == 0.5
    spec = (Path(__file__).resolve().parents[1] / "docs" / "spec-eval-set-v2.md").read_text()
    assert "NEG_MIN_OVERLAP = 0.5" in spec and "frozen" in spec.lower()
    assert C.report([], n_resamples=10)["settings"]["negation_min_overlap"] == 0.5


def test_polarity_judged_follows_the_overlap_gate():
    assert C.polarity_judged("The maximum dose is 40 mg per day.", EV) is True
    assert C.polarity_judged("Quillavex is taken with breakfast.", EV) is False
    assert C.polarity_judged("Zorbex tablets are stored at 25 degrees.", EV) is False


def test_report_counts_sentences_where_polarity_was_not_judged():
    recs = [{"id": "q", "sentences": [
        sent("The maximum dose is 40 mg per day."),
        sent("Quillavex is taken with breakfast."),
        sent("Zorbex tablets are stored at 25 degrees."),
        sent("Quillavex is taken with breakfast.", negation_mismatch=False)]}]    # a human judged this one
    rep = C.report(recs, n_resamples=50)
    assert rep["n_polarity_not_judged"] == 2
    assert rep["labels"]["negation_mismatch"]["n_polarity_not_judged"] == 2
    assert rep["labels"]["supported"].get("n_polarity_not_judged") is None


def test_cli_test_split_fails_when_valid_citations_have_no_evidence(tmp_path, capsys):
    rec = {"id": "q2", "sentences": [{"sentence": "valid ref, no text", "evidence": "", "cited": [3]}]}
    recs = tmp_path / "recs.jsonl"
    recs.write_text(json.dumps(rec) + "\n")
    eval_set = tmp_path / "set.jsonl"
    eval_set.write_text(json.dumps({"id": "q2", "split": "test"}) + "\n")
    out = tmp_path / "out.json"
    assert C.main([str(recs), "--eval-set", str(eval_set), "--split", "test", "--out", str(out)]) == 1
    assert "n_skipped_no_evidence" in capsys.readouterr().err
    assert not out.exists()                      # no numbers are written from a run that lost evidence
    eval_set.write_text(json.dumps({"id": "q2", "split": "tune"}) + "\n")
    assert C.main([str(recs), "--eval-set", str(eval_set), "--split", "tune", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["n_skipped_no_evidence"] == 1     # other splits report it instead


def test_cli_test_split_passes_when_nothing_was_skipped(tmp_path):
    recs = tmp_path / "recs.jsonl"
    recs.write_text(json.dumps({"id": "q1", "sentences": [sent("The maximum dose is 40 mg per day.")]}) + "\n")
    eval_set = tmp_path / "set.jsonl"
    eval_set.write_text(json.dumps({"id": "q1", "split": "test"}) + "\n")
    assert C.main([str(recs), "--eval-set", str(eval_set), "--split", "test", "--out", str(tmp_path / "o.json")]) == 0
