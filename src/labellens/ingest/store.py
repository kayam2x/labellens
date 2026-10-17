"""SQLite store for label versions (spec 4.1). Versions are never overwritten."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .parse import Label

DEFAULT_DB = Path(__file__).resolve().parents[3] / "data" / "labellens.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS labels(
  set_id TEXT NOT NULL,
  version TEXT NOT NULL,
  effective_time TEXT,
  brand TEXT,
  generic TEXT,
  rx_otc TEXT,
  hash TEXT NOT NULL,
  PRIMARY KEY (set_id, version)
);
CREATE INDEX IF NOT EXISTS labels_hash ON labels(hash);
CREATE TABLE IF NOT EXISTS sections(
  id TEXT PRIMARY KEY,            -- '{set_id}:{version}:{loinc_code}'
  set_id TEXT NOT NULL,
  version TEXT NOT NULL,
  loinc_code TEXT NOT NULL,
  title TEXT,
  text TEXT,
  FOREIGN KEY (set_id, version) REFERENCES labels(set_id, version)
);
CREATE INDEX IF NOT EXISTS sections_label ON sections(set_id, version);
CREATE INDEX IF NOT EXISTS sections_loinc ON sections(loinc_code);
CREATE TABLE IF NOT EXISTS tables(
  id TEXT PRIMARY KEY,            -- '{section_id}:t{n}'
  section_id TEXT NOT NULL REFERENCES sections(id),
  html TEXT,
  rows_json TEXT
);
CREATE INDEX IF NOT EXISTS tables_section ON tables(section_id);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


def connect(path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def upsert_label(con: sqlite3.Connection, lab: Label) -> str:
    """Insert a label version. Returns 'inserted', 'unchanged' or 'conflict'.

    'unchanged' = same (set_id, version) and same hash (skip re-indexing).
    'conflict'  = same (set_id, version) but different hash; existing row kept.
    """
    row = con.execute(
        "SELECT hash FROM labels WHERE set_id=? AND version=?", (lab.set_id, lab.version)
    ).fetchone()
    if row:
        return "unchanged" if row[0] == lab.hash else "conflict"
    con.execute(
        "INSERT INTO labels VALUES (?,?,?,?,?,?,?)",
        (lab.set_id, lab.version, lab.effective_time, lab.brand, lab.generic, lab.rx_otc, lab.hash),
    )
    for s in lab.sections:
        sid = f"{lab.set_id}:{lab.version}:{s.loinc_code}"
        con.execute(
            "INSERT OR IGNORE INTO sections VALUES (?,?,?,?,?,?)",
            (sid, lab.set_id, lab.version, s.loinc_code, s.title, s.text),
        )
        for i, t in enumerate(s.tables):
            con.execute(
                "INSERT OR IGNORE INTO tables VALUES (?,?,?,?)",
                (f"{sid}:t{i}", sid, t.html, json.dumps(t.rows, ensure_ascii=False)),
            )
    return "inserted"


def set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))
