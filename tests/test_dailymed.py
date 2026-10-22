"""DailyMed version history: SPL XML parser, history ingest (offline fake HTTP), G4 golden checks."""
import io
import zipfile
from pathlib import Path

from evals.generate import _validate_g4, generate, load, section_diff, validate
from labellens.ingest import connect
from labellens.ingest.dailymed import fetch_history, ingest_history, xml_from_zip
from labellens.ingest.parse import Label, Section, content_hash
from labellens.ingest.spl import parse_spl

FIX = Path(__file__).parent / "fixtures"
V1, V2 = (FIX / "spl_fx_v1.xml").read_bytes(), (FIX / "spl_fx_v2.xml").read_bytes()


def test_parse_spl_sections_and_metadata():
    lab = parse_spl(V1)
    assert (lab.set_id, lab.version, lab.effective_time) == ("fx-spl", "1", "20220301")
    assert lab.brand == "Fixturol" and lab.generic == "FIXTUROLAMINE"
    assert lab.rx_otc == "HUMAN PRESCRIPTION DRUG"
    codes = [s.loinc_code for s in lab.sections]
    assert codes == ["34067-9", "34068-7", "34081-0"]  # LOINC map order; 48780-1 listing skipped
    dosing = lab.sections[1]
    assert dosing.title == "Dosage and Administration"
    # openFDA-style flattening: title + text + table cells + nested subsection, single-spaced
    assert dosing.text.startswith("2 DOSAGE AND ADMINISTRATION The recommended starting dose is 10 mg")
    assert "eGFR Dose 30-60 5 mg" in dosing.text and "2.2 Pediatric Use" in dosing.text
    assert dosing.tables[0].rows == [["eGFR", "Dose"], ["30-60", "5 mg"]]
    assert "urn:hl7" not in dosing.tables[0].html and dosing.tables[0].html.startswith("<table")
    assert len(lab.hash) == 64 and lab.hash != parse_spl(V2).hash


def _zip(xml: bytes) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("img.jpg", b"x")
        z.writestr("doc.xml", xml)
    return b.getvalue()


class Resp:
    def __init__(self, json=None, content=b""):
        self._j, self.content = json, content

    def json(self):
        return self._j


def fake_get(url):
    if "history.json" in url:
        hist = [{"spl_version": v, "published_date": "x"} for v in (3, 2, 1)]
        return Resp({"data": {"history": hist}, "metadata": {"next_page_url": "null"}})
    if "version=2" in url:
        return Resp(content=_zip(V2))
    if "version=1" in url:
        return Resp(content=_zip(V1))
    raise AssertionError(url)


def test_history_and_zip_helpers():
    assert [h["spl_version"] for h in fetch_history("fx-spl", fake_get)] == [3, 2, 1]
    assert xml_from_zip(_zip(V1)) == V1


def _latest_v3(text: str) -> Label:
    secs = [Section("34068-7", "Dosage and Administration", text)]
    lab = Label("fx-spl", "3", "20260101", "Fixturol", "FIXTUROLAMINE", "HUMAN PRESCRIPTION DRUG", secs)
    lab.hash = content_hash(secs)
    return lab


def test_ingest_history_stores_older_versions(tmp_path):
    from labellens.ingest.store import upsert_label
    con = connect(tmp_path / "h.db")
    upsert_label(con, _latest_v3("2 DOSAGE AND ADMINISTRATION Take 5 mg once daily. Never exceed 15 mg in a single day for any adult."))
    con.commit()
    stats = ingest_history(con, n_labels=5, per_label=2, get=fake_get, sleep=0, log=lambda *_: None)
    assert stats["inserted"] == 2 and stats["labels"] == 1
    vers = {r[0] for r in con.execute("SELECT version FROM labels WHERE set_id='fx-spl'")}
    assert vers == {"1", "2", "3"}
    assert con.execute("SELECT COUNT(*) FROM tables WHERE section_id='fx-spl:1:34068-7'").fetchone()[0] == 1
    # re-run is idempotent: nothing overwritten
    again = ingest_history(con, n_labels=5, per_label=2, get=fake_get, sleep=0, log=lambda *_: None)
    assert again["unchanged"] == 2 and "inserted" not in again
    con.close()

    db = str(tmp_path / "h.db")
    items = [i for i in generate(db, total=50) if i.category == "G4"]
    assert items, "expected G4 items from the stored versions"
    for it in items:
        a, b = it.gold
        assert a["section_id"] == f"fx-spl:{a['version']}:{a['section']}"
        assert int(b["version"]) > int(a["version"]) and a["section"] == b["section"]
        assert a["version"] in it.question and b["version"] in it.question
    kept, _ = validate(items, db)
    assert kept == items

    by_set, secs, _ = load(db)
    latest = {s: v[-1] for s, v in by_set.items()}
    bad = items[0]
    swapped = type(bad)(**{**bad.__dict__, "gold": [bad.gold[1], bad.gold[0]]})
    assert _validate_g4(swapped, by_set, secs, latest) == "g4_not_consecutive"
    short = type(bad)(**{**bad.__dict__, "answer_hint": "2 DOSAGE AND ADMINISTRATION"})
    assert _validate_g4(short, by_set, secs, latest) == "g4_hint_too_short"
    a = bad.gold[0]
    old_txt = secs[a["section_id"]] if isinstance(secs.get(a["section_id"]), str) else None
    if old_txt:
        both = [w for w in old_txt.split(". ") if len(w.split()) >= 8 and w in secs[bad.gold[1]["section_id"]]]
        if both:
            same = type(bad)(**{**bad.__dict__, "answer_hint": both[0]})
            assert _validate_g4(same, by_set, secs, latest) in ("g4_hint_not_a_change", "g4_hint_not_in_diff")


def test_section_diff_ignores_formatting():
    old = "Take 10 mg once daily with food. Store at room temperature away from light."
    assert section_diff(old, old.upper().replace(" ", "  ")) == ([], [])
    added, removed = section_diff(old, old + " Do not exceed 40 mg per day in adults.")
    assert added == ["Do not exceed 40 mg per day in adults."] and removed == []
