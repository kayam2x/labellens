"""Hand-check sheet builder, on synthetic rows (no corpus, no models)."""
import csv
import json

import evals.tune as T
from evals import handcheck as H


def _row(i, answerable, answered=True, cat="G1"):
    num = i.split("-")[-1]
    verification = [{"sentence": f"Answer text {num}.", "cited": [1], "score": 0.9}] if answered else []
    return {"id": i, "category": cat, "answerable": answerable,
            "gold": [{"set_id": "S", "section": "34068-7", "version": None}] if answerable else [],
            "question": "Question " + i.replace("-", "_") + "?", "llm": "x", "embedder": "e", "top_score": 1.0,
            "retrieved": [{"n": 1, "chunk_id": f"c-{i}", "set_id": "S", "version": "1", "section": "34068-7", "score": 1.0}],
            "raw_answer": f"Answer text {num}. [1]" if answered else "NOT_FOUND", "not_found": not answered,
            "verification": verification, "latency_ms": 1, "tokens": {"prompt": 1, "completion": 1}}


def _setup(tmp_path, monkeypatch, g5_answered=4):
    monkeypatch.setitem(T._SCOPE, "off", True)       # no corpus DB needed
    monkeypatch.setitem(T._SCOPE, "g", None)
    old = [_row(f"g1-{n:04d}", True) for n in range(5)]
    fresh = [_row(f"g2-{n:04d}", True, answered=n % 4 != 0, cat="G2") for n in range(80)]
    g5 = [_row(f"g5n-fic-{n:04d}", False, answered=n < g5_answered, cat="G5") for n in range(20)]
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text("".join(json.dumps({"chunk_id": r["retrieved"][0]["chunk_id"], "drug_names": ["Drug"],
                                          "section_title": "Dosage", "text": "SOURCE TEXT " + r["id"].split("-")[-1]}) + "\n"
                              for r in old + fresh + g5))
    return old + fresh + g5, {r["id"] for r in old}, {r["id"] for r in g5}, chunks


def test_sheet_shape_and_blinding(tmp_path, monkeypatch):
    rows, old_ids, g5_ids, chunks = _setup(tmp_path, monkeypatch)
    sheet, key, n_ans = H.build(rows, old_ids, g5_ids, chunks)
    assert len(sheet) == 34 and n_ans == 4                                # 30 + the 4 that got answers
    assert [k["group"] for k in key].count("answerable") == 30
    assert [k["group"] for k in key].count("unanswerable") == 4          # only 4 were answered: no padding
    assert not {k["id"] for k in key} & old_ids                           # none from the earlier sample
    assert all(k["id"].startswith(("g2-", "g5n-")) for k in key)
    # blank grade columns, no gold, no group or id in the sheet
    assert set(sheet[0]) == set(H.HEADER)
    assert all(not s["answer_correct"] and not s["citations_support"] and not s["notes"] for s in sheet)
    blob = json.dumps(sheet)
    assert "answer_hint" not in blob and "gold" not in blob and "g5n-" not in blob and "g2-" not in blob and "g1-" not in blob
    assert [s["row"] for s in sheet][:3] == ["hc-01", "hc-02", "hc-03"]
    # citations carry their source text
    s = sheet[0]
    assert "SOURCE TEXT" in s["citations"] and s["answer"].endswith("[1]")


def test_ten_unanswerable_when_enough_were_answered(tmp_path, monkeypatch):
    rows, old_ids, g5_ids, chunks = _setup(tmp_path, monkeypatch, g5_answered=15)
    sheet, key, n_ans = H.build(rows, old_ids, g5_ids, chunks)
    assert len(sheet) == 40 and n_ans == 15
    assert [k["group"] for k in key].count("unanswerable") == 10


def test_seeded_and_seed_changes_sample(tmp_path, monkeypatch):
    rows, old_ids, g5_ids, chunks = _setup(tmp_path, monkeypatch, g5_answered=15)
    a = H.build(rows, old_ids, g5_ids, chunks)[1]
    assert a == H.build(rows, old_ids, g5_ids, chunks)[1]
    assert a != H.build(rows, old_ids, g5_ids, chunks, seed=H.SEED + 99)[1]


def test_refused_questions_never_appear(tmp_path, monkeypatch):
    rows, old_ids, g5_ids, chunks = _setup(tmp_path, monkeypatch)
    refused = {r["id"] for r in rows if not r["verification"]}
    assert not {k["id"] for k in H.build(rows, old_ids, g5_ids, chunks)[1]} & refused


def test_main_writes_csv_files(tmp_path, monkeypatch):
    rows, old_ids, g5_ids, chunks = _setup(tmp_path, monkeypatch)
    raw, old = tmp_path / "full.jsonl", tmp_path / "old.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    old.write_text("".join(json.dumps(r) + "\n" for r in rows if r["id"] in old_ids))
    g5file = tmp_path / "g5.jsonl"
    from evals.schema import GoldItem, save_golden
    save_golden([GoldItem(id=i, category="G5", question="q", answerable=False) for i in sorted(g5_ids)], g5file)
    out, key = tmp_path / "hc.csv", tmp_path / "key.csv"
    H.main(["--raw", str(raw), "--old-raw", str(old), "--g5-new", str(g5file), "--chunks", str(chunks),
            "--out", str(out), "--key", str(key)])
    got = list(csv.DictReader(out.open()))
    assert len(got) == 34 and list(got[0]) == H.HEADER
    assert list(csv.DictReader(key.open()))[0].keys() == {"row", "id", "group", "category"}
