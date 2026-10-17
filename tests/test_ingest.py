import json
from pathlib import Path

from labellens.ingest import connect, ingest_records, parse_record
from labellens.ingest.__main__ import main
from labellens.ingest.fetch import iter_file
from labellens.ingest.parse import parse_table

FIX = Path(__file__).parent / "fixtures" / "sample_labels.json"


def records():
    return list(iter_file(FIX))


def test_parse_sections_by_loinc():
    lab = parse_record(records()[0])
    codes = {s.loinc_code for s in lab.sections}
    assert {"34066-1", "34067-9", "34068-7", "34070-3"} <= codes
    assert lab.brand == "FIXTUREFORMIN" and lab.rx_otc == "HUMAN PRESCRIPTION DRUG"
    assert len(lab.hash) == 64


def test_table_extraction():
    lab = parse_record(records()[0])
    dosing = next(s for s in lab.sections if s.loinc_code == "34068-7")
    rows = dosing.tables[0].rows
    assert rows[0] == ["eGFR (mL/min/1.73 m2)", "Max daily dose"]
    assert ["30-45", "1000 mg"] in rows
    assert parse_table("<not a table") == []


def test_ingest_versions_rx_only_and_idempotent(tmp_path):
    con = connect(tmp_path / "t.db")
    stats = ingest_records(con, records())
    assert stats["inserted"] == 3 and stats["skipped_non_rx"] == 1
    versions = con.execute(
        "SELECT version FROM labels WHERE set_id='fx-metformin' ORDER BY version").fetchall()
    assert versions == [("1",), ("2",)]
    # second run: unchanged hashes, nothing re-inserted
    stats2 = ingest_records(con, records())
    assert stats2["unchanged"] == 3 and stats2.get("inserted", 0) == 0
    t = con.execute("SELECT rows_json FROM tables").fetchone()
    assert json.loads(t[0])[2] == ["30-45", "1000 mg"]


def test_conflict_never_overwrites(tmp_path):
    con = connect(tmp_path / "t.db")
    recs = records()
    ingest_records(con, recs[:1])
    changed = dict(recs[0], contraindications=["different"])
    stats = ingest_records(con, [changed])
    assert stats["conflict"] == 1
    txt = con.execute("SELECT text FROM sections WHERE id='fx-metformin:1:34070-3'").fetchone()[0]
    assert "Severe renal" in txt


def test_cli_file_source(tmp_path):
    db = tmp_path / "cli.db"
    assert main(["--subset", "2", "--file", str(FIX), "--db", str(db)]) == 0
    con = connect(db)
    assert con.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == 2
