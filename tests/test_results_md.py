"""results.md regeneration (issues #4 and #6): the 'Older run' label survives, every number carries its n,
and the held-out intervals come straight from evals/audit_replay.json. No models, no network."""
import json
import re
import shutil
from pathlib import Path

import pytest

from evals.run import fmt, main, older_run_note, render_md

EVALS = Path(__file__).resolve().parent.parent / "evals"
LABEL = re.compile(r"^> \*\*Older run \(2026-10-31\)\.\*\*", re.M)


def _res(generated_at="2026-10-31 21:29:40"):
    return {
        "k": 8, "generated_at": generated_at,
        "golden": {"n": 10, "by_cat": {"G1": 2, "G2": 2, "G3": 2, "G4": 2, "G5": 2}},
        "env": {"embedder": "e", "reranker": "r", "llm": "l", "judge": None, "warnings": []},
        "retrieval": {"hybrid": {"recall@k": 0.5, "mrr": 0.4, "n": 8, "p50_ms": 1.0, "p95_ms": 2.0,
                                 "recall_by_cat": {"G1": 0.5, "G2": 0.5, "G3": 0.5, "G4": 0.5}}},
        "answers": {"n": 10, "abstention_accuracy": 0.5, "abstention_by_cat": {"G5": 1.0}, "citation_precision": 0.5,
                    "verifier_support": 0.5, "p50_ms": 1.0, "p95_ms": 2.0, "tokens_per_query": 1.0,
                    "cost_per_query_usd": 0.0, "suggested_min_score": 0.1, "min_score_accuracy": 0.5},
        "judge": None, "ragas": None,
        "per_question": [{"citation_precision": 0.5}, {"citation_precision": None}, {"citation_precision": 1.0}],
    }


PRIOR = ("# x\n\n## End-to-end (hybrid_rerank + answer)\n\n"
         "> **Older run (2026-10-31).** This block predates the current pipeline. It was not regenerated.\n")


def test_label_survives_regeneration_of_the_same_run():
    md = render_md(_res(), PRIOR)
    assert "> **Older run (2026-10-31).** This block predates the current pipeline. It was not regenerated." in md
    # the label sits between the End-to-end heading and its table
    head, table = md.index("## End-to-end"), md.index("| Metric | Value | n |")
    assert head < LABEL.search(md).start() < table


def test_label_is_not_carried_onto_a_fresh_run():
    assert "Older run" not in render_md(_res("2026-12-20 09:00:00"), PRIOR)
    assert older_run_note(PRIOR, "2026-12-20 09:00:00") is None
    assert "Older run" not in render_md(_res(), None)   # nothing to carry over


def test_every_end_to_end_number_has_a_sample_size():
    md = render_md(_res(), PRIOR)
    rows = md.split("| Metric | Value | n |")[1].split("\n\n")[0].strip().splitlines()[1:]
    assert len(rows) == 11
    for row in rows:
        assert row.rstrip("|").split("|")[-1].strip(), row
    assert "| Citation precision | 50.0% | 2 answered answerable |" in md   # counts only answered answerable
    assert "n = 8 answerable questions per mode (G1 2, G2 2, G3 2, G4 2)" in md


def test_percentages_use_the_one_repo_rounding_rule():
    # same rule as web/lib/format.ts (nearest, exact ties to even); web/lib/pages-agree.test.ts pins 87.2 for README
    assert fmt(0.8717948717948718, 1) == "87.2" and fmt(0.8625, 1) == "86.2" and fmt(0.8125, 1) == "81.2"


@pytest.fixture
def copy_of_evals(tmp_path):
    for f in ("results.json", "results.md", "audit_replay.json"):
        shutil.copy(EVALS / f, tmp_path / f)
    return tmp_path


def test_render_only_keeps_label_and_does_not_touch_results_json(copy_of_evals):
    before = (copy_of_evals / "results.json").read_bytes()
    main(["--render-only", "--out", str(copy_of_evals)])
    assert (copy_of_evals / "results.json").read_bytes() == before
    assert LABEL.search((copy_of_evals / "results.md").read_text())
    # a second pass changes nothing
    once = (copy_of_evals / "results.md").read_text()
    main(["--render-only", "--out", str(copy_of_evals)])
    assert (copy_of_evals / "results.md").read_text() == once


def test_render_only_without_a_prior_label_does_not_invent_one(copy_of_evals):
    (copy_of_evals / "results.md").unlink()
    main(["--render-only", "--out", str(copy_of_evals)])
    assert "Older run" not in (copy_of_evals / "results.md").read_text()


def test_committed_results_md_is_what_the_generator_writes():
    res = json.loads((EVALS / "results.json").read_text())
    prior = (EVALS / "results.md").read_text()
    audit = json.loads((EVALS / "audit_replay.json").read_text())
    assert LABEL.search(prior), "the Older run label is missing from evals/results.md"
    assert render_md(res, prior, audit) == prior


def test_audit_section_copies_the_bootstrap_numbers():
    audit = json.loads((EVALS / "audit_replay.json").read_text())
    md = render_md(json.loads((EVALS / "results.json").read_text()), None, audit)
    for key, label in (("chosen", "chosen on the tune half"), ("defaults", "deployed defaults")):
        b = audit[f"bootstrap_{key}_gate_on"]
        for metric, name in (("balanced_accuracy", "Balanced accuracy"), ("citation_precision", "Citation precision"),
                             ("answer_rate_answerable", "Answered of answerable"),
                             ("refusal_rate_unanswerable", "Refusal of unanswerable")):
            ci = b[metric]
            row = next(l for l in md.splitlines() if l.startswith(f"| {name} | {label}"))
            assert f"{fmt(ci['point'], 1)}%" in row
            assert f"{fmt(ci['lo'], 1)} to {fmt(ci['hi'], 1)}%" in row
            assert row.split("|")[-2].strip().startswith(str(ci["n"]))
