"""tune.py --full / --out / --raw plumbing, without any model."""
import json

import pytest

import evals.tune as T


def test_read_rows_last_row_per_id_wins(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [{"id": "a", "error": "boom"}, {"id": "b"}, {"id": "a", "x": 1}]))
    rows = {r["id"]: r for r in T.read_rows(p)}
    assert rows["a"] == {"id": "a", "x": 1} and len(rows) == 2
    assert T.read_rows(tmp_path / "missing.jsonl") == []


def test_full_collect_refuses_the_old_raw_file(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "LOCK", tmp_path / "lock")
    a = T.argparse.Namespace(full=True, out=str(T.RAW), llm=None, golden=str(T.ROOT / "golden.jsonl"),
                             per_cat=10, g5_new=str(T.G5_NEW))
    with pytest.raises(SystemExit, match="answers_raw.jsonl"):
        T.collect(a)


def test_full_collect_never_falls_back_to_the_stub(tmp_path, monkeypatch):
    import evals.run as R
    monkeypatch.setattr(T, "LOCK", tmp_path / "lock")
    monkeypatch.setattr(R, "ollama_up", lambda: False)
    a = T.argparse.Namespace(full=True, out=str(tmp_path / "o.jsonl"), llm=None,
                             golden=str(T.ROOT / "golden.jsonl"), per_cat=10, g5_new=str(T.G5_NEW))
    with pytest.raises(SystemExit, match="StubLLM"):
        T.collect(a)
    assert not (tmp_path / "o.jsonl").exists()


def test_second_collect_is_refused_while_one_holds_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "LOCK", tmp_path / "lock")
    h = T._take_lock()
    try:
        with pytest.raises(SystemExit, match="one model job at a time"):
            T._take_lock()
    finally:
        h.close()
    T._take_lock().close()                                       # free again after release


def test_default_paths_are_unchanged():
    assert T.RAW.name == "answers_raw.jsonl" and T.FULL_RAW.name == "answers_raw_full.jsonl"
    assert T.FULL_LLM == "ollama:qwen2.5:7b-instruct"


def test_split_ids_full_covers_all_360(monkeypatch):
    tune_ids, test_ids = T.split_ids(str(T.ROOT / "golden.jsonl"), full=True)
    assert len(tune_ids | test_ids) == 360 and not tune_ids & test_ids
    old_tune, old_test = T.split_ids(str(T.ROOT / "golden.jsonl"), 10)
    assert len(old_tune | old_test) == 100                       # the original plan is unchanged


def test_report_refuses_to_overwrite_old_results(tmp_path):
    raw = tmp_path / "other.jsonl"
    raw.write_text("")
    a = T.argparse.Namespace(raw=str(raw), out=str(T.ROOT / "tune_results.json"), full=False,
                             golden=str(T.ROOT / "golden.jsonl"), per_cat=10, g5_new=str(T.G5_NEW))
    with pytest.raises(SystemExit, match="tune_results.json"):
        T.report(a)
