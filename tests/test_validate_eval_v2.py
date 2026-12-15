"""Validator for the v2 eval set (docs/spec-eval-set-v2.md). No models, no network.

Fixtures are synthetic strings so no real medical question is invented here.
"""
import copy
import hashlib
import json
from pathlib import Path

import pytest

import evals.tune as T
from evals import validate_eval_v2 as V

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "evals" / "eval_set_v2_template.jsonl"
SET_ID = "017bc6a3-5b3d-2381-e063-6394a90abece"


def good(i=1, **kw):
    row = {
        "id": f"v2-{i:04d}",
        "question": f"synthetic question number {i} alpha{i} bravo{i} charlie{i} delta{i}",
        "answerable": True,
        "drug": "synthetic-drug",
        "gold_source": f"{SET_ID}:34070-3",
        "gold_span": "Synthetic verbatim span.",
        "split": "tune",
        "author": "owner",
        "date": "2026-12-15",
    }
    row.update(kw)
    return row


def unanswerable(i=2, **kw):
    row = good(i, answerable=False, gold_source=None, gold_span=None,
               expected_challenge="unanswerable")
    row.update(kw)
    return row


@pytest.fixture(scope="module")
def refs():
    return V.load_references()


@pytest.fixture
def small_refs():
    return V.References(
        heldout={"g1-9001": "What is the maximum daily dose of Zorbex?"},
        g5_frozen={"g5n-fic-9001": "Is Quillavex safe in pregnancy?"},
    )


def codes(report):
    return [e.code for e in report.errors]


def check(rows, refs, **kw):
    return V.validate_rows(rows, refs, **kw)


# ---- the two reference sets ---------------------------------------------------------------

def test_heldout_reference_is_the_existing_50_question_test_half(refs):
    rows = T.read_rows(T.RAW)
    _, test = T.split(rows)
    assert set(refs.heldout) == {r["id"] for r in test}
    assert len(refs.heldout) == 50
    assert all(q.strip() for q in refs.heldout.values())
    digest = hashlib.sha256("\n".join(sorted(refs.heldout)).encode()).hexdigest()
    assert digest == V.HELDOUT_IDS_SHA256


def test_frozen_g5_reference_matches_the_tune_plan_freeze(refs):
    assert len(refs.g5_frozen) == 60
    assert all(i.startswith("g5n-") for i in refs.g5_frozen)
    digest = hashlib.sha256("\n".join(sorted(refs.g5_frozen)).encode()).hexdigest()
    # sha256 recorded in feat/arch:docs/handoff/tune-plan.md ("New G5 ids")
    assert digest == "a209ef6811b38e5ce53b8dd121205f43f50286e9cda1f4ae6212bfe5899ead82"
    assert digest == V.FROZEN_G5_IDS_SHA256


def test_changed_reference_is_refused(tmp_path):
    g5 = tmp_path / "golden_g5_new.jsonl"
    g5.write_text(json.dumps({"id": "g5n-fic-0001", "question": "x"}) + "\n")
    with pytest.raises(V.ReferenceError):
        V.load_references(g5_path=g5)


# ---- schema ---------------------------------------------------------------------------------

def test_valid_rows_pass(small_refs):
    rep = check([good(1), unanswerable(2, split="test")], small_refs)
    assert rep.errors == []


def test_optional_challenge_may_be_absent(small_refs):
    assert check([good(1)], small_refs).errors == []


@pytest.mark.parametrize("field", ["id", "question", "answerable", "drug", "gold_source",
                                   "gold_span", "split", "author", "date"])
def test_missing_required_field(small_refs, field):
    row = good(1)
    del row[field]
    assert "missing-field" in codes(check([row], small_refs))


def test_unknown_field_rejected(small_refs):
    assert "unknown-field" in codes(check([good(1, extra="x")], small_refs))


@pytest.mark.parametrize("kw", [
    {"id": "bad-id"}, {"id": "v2-1"}, {"question": "   "}, {"answerable": "yes"},
    {"answerable": 1}, {"drug": ""}, {"split": "dev"}, {"author": ""},
    {"date": "12/15/2026"}, {"date": "2026-13-40"}, {"gold_source": "not a source"},
    {"gold_source": "label-1/section"}, {"gold_span": "   "},
    {"expected_challenge": "typo-tag"},
])
def test_bad_value_rejected(small_refs, kw):
    assert check([good(1, **kw)], small_refs).errors


def test_answerable_needs_gold(small_refs):
    assert "gold-required" in codes(check([good(1, gold_source=None)], small_refs))
    assert "gold-required" in codes(check([good(1, gold_span=None)], small_refs))


def test_unanswerable_must_not_have_gold(small_refs):
    assert "gold-forbidden" in codes(check([unanswerable(2, gold_span="text")], small_refs))
    assert "gold-forbidden" in codes(check([unanswerable(2, gold_source=f"{SET_ID}:34070-3")], small_refs))


def test_unanswerable_tag_only_on_unanswerable_rows(small_refs):
    assert "challenge-mismatch" in codes(check([good(1, expected_challenge="unanswerable")], small_refs))


@pytest.mark.parametrize("author", ["generated", "Template", "claude", "GPT-4", "llm", "auto"])
def test_machine_authors_rejected(small_refs, author):
    assert "author-not-owner" in codes(check([good(1, author=author)], small_refs))


# ---- duplicates and leakage --------------------------------------------------------------------

def test_duplicate_ids(small_refs):
    rep = check([good(1), good(1, question="a totally different question text here")], small_refs)
    assert "duplicate-id" in codes(rep)


def test_duplicate_question_text_after_normalizing(small_refs):
    a = good(1, question="Does synthetic drug cause X?")
    b = good(2, question="does  SYNTHETIC drug cause x")
    assert "duplicate-question" in codes(check([a, b], small_refs))


def test_leak_against_heldout_text(small_refs):
    row = good(1, question="  what is the MAXIMUM daily dose of Zorbex ")
    rep = check([row], small_refs)
    assert "leak-heldout-text" in codes(rep)
    assert "g1-9001" in rep.errors[0].message


def test_leak_against_frozen_g5_text(small_refs):
    row = unanswerable(2, question="Is Quillavex safe in pregnancy")
    assert "leak-g5-text" in codes(check([row], small_refs))


@pytest.mark.parametrize("bad_id, code", [("g1-9001", "leak-heldout-id"), ("g5n-fic-9001", "leak-g5-id")])
def test_leak_by_id(small_refs, bad_id, code):
    assert code in codes(check([good(1, id=bad_id)], small_refs))


def test_near_duplicate_is_a_warning_not_an_error(small_refs):
    long_q = "what is the maximum recommended daily dose of zorbex for an adult patient with normal kidney function"
    refs = V.References(heldout={"g1-9001": long_q}, g5_frozen={})
    row = good(1, question=long_q + " today")
    rep = check([row], refs)
    assert rep.errors == []
    assert any(w.code == "near-duplicate-heldout" for w in rep.warnings)


def test_unrelated_question_does_not_leak(small_refs):
    rep = check([good(1)], small_refs)
    assert rep.errors == [] and rep.warnings == []


def test_normalize_text():
    assert V.normalize("  Does X cause Y?? ") == V.normalize("does x cause y")
    assert V.normalize("5-mg DOSE") == V.normalize("5 mg dose")


# ---- placeholders -------------------------------------------------------------------------------

def placeholder(i):
    return {"id": f"v2-{i:04d}", "question": "TODO: write question", "answerable": "TODO",
            "drug": "TODO", "gold_source": "TODO", "gold_span": "TODO", "split": "TODO",
            "author": "TODO", "date": "TODO"}


def test_placeholder_rows_pass_default_with_warning(small_refs):
    rep = check([placeholder(1), placeholder(2)], small_refs)
    assert rep.errors == []
    assert sum(w.code == "placeholder" for w in rep.warnings) == 2


def test_placeholder_rows_still_need_unique_ids(small_refs):
    assert "duplicate-id" in codes(check([placeholder(1), placeholder(1)], small_refs))


def test_placeholder_rows_fail_strict(small_refs):
    rep = check([placeholder(1)], small_refs, strict_counts=True)
    assert "placeholder-in-release" in codes(rep)


# ---- file level --------------------------------------------------------------------------------

def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_validate_file_reports_line_numbers_for_bad_json(tmp_path, small_refs):
    p = tmp_path / "v2.jsonl"
    p.write_text(json.dumps(good(1)) + "\n\n{not json\n")
    rep = V.validate_file(p, small_refs)
    err = [e for e in rep.errors if e.code == "bad-json"]
    assert err and err[0].line == 3


def test_row_must_be_an_object(tmp_path, small_refs):
    p = tmp_path / "v2.jsonl"
    p.write_text("[1, 2]\n")
    assert "not-object" in codes(V.validate_file(p, small_refs))


def test_empty_file_ok_by_default_fails_strict(tmp_path, small_refs):
    p = tmp_path / "v2.jsonl"
    p.write_text("")
    assert V.validate_file(p, small_refs).errors == []
    assert "count-total" in codes(V.validate_file(p, small_refs, strict_counts=True))


def test_missing_file_is_an_error(tmp_path, small_refs):
    assert "no-file" in codes(V.validate_file(tmp_path / "nope.jsonl", small_refs))


# ---- strict counts ------------------------------------------------------------------------------

def release_rows(total=150, answerable=60, test_share=0.6):
    rows = []
    n_test = round(total * test_share)
    n_test_ans = round(answerable * test_share)
    for i in range(1, total + 1):
        is_ans = i <= answerable
        if is_ans:
            in_test = i <= n_test_ans
        else:
            in_test = (i - answerable) <= (n_test - n_test_ans)
        split = "test" if in_test else "tune"
        rows.append(good(i, split=split) if is_ans else unanswerable(i, split=split))
    return rows


def test_release_set_at_the_minimum_passes_strict(small_refs):
    rep = check(release_rows(), small_refs, strict_counts=True)
    assert rep.errors == [], rep.errors
    assert rep.stats["total"] == 150 and rep.stats["answerable"] == 60


def test_default_mode_ignores_counts(small_refs):
    assert check(release_rows(total=12, answerable=3), small_refs).errors == []


def test_strict_needs_150_total(small_refs):
    assert "count-total" in codes(check(release_rows(total=149, answerable=60), small_refs, strict_counts=True))


def test_strict_needs_60_answerable(small_refs):
    rep = check(release_rows(total=150, answerable=59), small_refs, strict_counts=True)
    assert "count-answerable" in codes(rep)


def test_strict_split_ratio(small_refs):
    rep = check(release_rows(test_share=0.3), small_refs, strict_counts=True)
    assert "split-ratio" in codes(rep)


def test_strict_each_split_needs_answerable_rows(small_refs):
    rows = release_rows()
    for r in rows:
        if r["answerable"]:
            r["split"] = "test"
    assert "split-answerable" in codes(check(rows, small_refs, strict_counts=True))


def test_stats_include_split_id_digests(small_refs):
    rep = check(release_rows(), small_refs)
    for s in ("tune", "test"):
        ids = sorted(r["id"] for r in release_rows() if r["split"] == s)
        assert rep.stats[f"{s}_ids_sha256"] == hashlib.sha256("\n".join(ids).encode()).hexdigest()


# ---- CLI ----------------------------------------------------------------------------------------

def test_cli_exit_codes(tmp_path, capsys):
    p = write(tmp_path / "v2.jsonl", [good(1)])
    assert V.main([str(p)]) == 0
    assert "0 errors" in capsys.readouterr().out
    assert V.main([str(p), "--strict-counts"]) == 1
    out = capsys.readouterr().out
    assert "count-total" in out
    bad = write(tmp_path / "bad.jsonl", [good(1, split="dev")])
    assert V.main([str(bad)]) == 1


# ---- starter template ---------------------------------------------------------------------------

def test_template_has_10_placeholder_rows_in_the_exact_schema():
    rows = [json.loads(l) for l in TEMPLATE.read_text().splitlines() if l.strip()]
    assert len(rows) == 10
    required = set(V.REQUIRED_FIELDS)
    for r in rows:
        assert required <= set(r) <= required | set(V.OPTIONAL_FIELDS)
        assert r["question"].startswith("TODO")
    assert len({r["id"] for r in rows}) == 10


def test_template_validates_by_default_and_fails_release(refs):
    rep = V.validate_file(TEMPLATE, refs)
    assert rep.errors == []
    assert sum(w.code == "placeholder" for w in rep.warnings) == 10
    assert V.validate_file(TEMPLATE, refs, strict_counts=True).errors
