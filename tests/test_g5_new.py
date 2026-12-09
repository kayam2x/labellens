"""The 60 new unanswerable questions (evals/golden_g5_new.jsonl): shape, disjointness, corpus checks."""
import collections
import json
from pathlib import Path

import pytest

from evals.generate import FAKE_DRUGS
from evals.schema import load_golden

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "evals" / "golden_g5_new.jsonl"
OLD = ROOT / "evals" / "golden.jsonl"
CHUNKS = ROOT / "data" / "index" / "chunks.jsonl"


def test_new_g5_shape():
    items = load_golden(NEW)                       # validates: G5, unanswerable, no gold
    assert len(items) == 60
    assert all(i.id.startswith("g5n-") for i in items)
    kinds = collections.Counter(i.id.split("-")[1] for i in items)
    assert kinds == {"fic": 20, "real": 20, "judg": 20}
    assert len({i.id for i in items}) == 60 and len({i.question for i in items}) == 60


def test_new_g5_is_disjoint_from_old_golden():
    new, old = load_golden(NEW), load_golden(OLD)
    assert not {i.id for i in new} & {i.id for i in old}
    assert not {i.question.strip().lower() for i in new} & {i.question.strip().lower() for i in old}
    old_g5 = " ".join(i.question for i in old if i.category == "G5").lower()
    assert not any(f.lower() in " ".join(i.question for i in new).lower() for f in FAKE_DRUGS)
    for i in new:
        for d in i.drugs:
            assert d.lower() not in old_g5, f"{i.id}: {d} was already asked about in the old G5"


def test_full_plan_is_360_questions():
    import evals.tune as T
    items = T.full_items(str(OLD), str(NEW))
    assert len(items) == 360 and len({i.id for i in items}) == 360
    assert sum(i.category == "G5" for i in items) == 120


def test_full_items_rejects_overlap(tmp_path):
    import evals.tune as T
    from evals.schema import GoldItem, save_golden
    old = load_golden(OLD)
    dup = next(i for i in old if i.category == "G5")
    p = tmp_path / "n.jsonl"
    save_golden([GoldItem(id="g5n-x-0001", category="G5", question=dup.question, answerable=False)], p)
    with pytest.raises(ValueError):
        T.full_items(str(OLD), str(p))


@pytest.mark.skipif(not CHUNKS.exists(), reason="corpus index not built")
def test_new_g5_against_corpus():
    from evals.generate_g5_new import NEW_FAKES, REAL_T, scan_corpus, build
    names, hits, fake_hits, _, _ = scan_corpus(CHUNKS, NEW_FAKES)
    assert not fake_hits                                         # fictional names appear nowhere
    items = load_golden(NEW)
    for i in items:
        if i.id.startswith("g5n-fic-"):
            assert not i.drugs
        else:
            assert i.drugs and all(d in names for d in i.drugs)      # real drugs
    for i in items:                                              # the question's topic is absent from that drug's label
        for tmpl, term in REAL_T:
            if i.id.startswith("g5n-real-") and i.question.startswith(tmpl.split("{")[0]):
                assert term not in hits.get(i.drugs[0], set())
    again = build(CHUNKS, OLD)                                   # reproducible from the corpus
    assert [json.loads(json.dumps(i.__dict__)) for i in again] == [i.__dict__ for i in items]
