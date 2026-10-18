"""DailyMed SPL version history (spec 4.1, needed for G4).

openFDA only carries the latest version of each set_id. This module asks the DailyMed v2 API
for each label's version history, downloads older SPL versions, parses them with `spl.parse_spl`
and stores them as extra (set_id, version) rows. Stored versions are never overwritten.

python -m labellens.ingest.dailymed --labels 60 --per-label 2
"""
from __future__ import annotations

import argparse
import io
import sqlite3
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests

from .spl import parse_spl
from .store import DEFAULT_DB, connect, set_meta, upsert_label

BASE = "https://dailymed.nlm.nih.gov/dailymed"
HISTORY = BASE + "/services/v2/spls/{setid}/history.json"
# The v2 `/spls/{setid}.xml` endpoint ignores ?version= and always returns the latest,
# so past versions come from the per-version SPL zip (which holds the XML plus images).
VERSION_ZIP = BASE + "/getFile.cfm?setid={setid}&type=zip&version={version}"

Getter = Callable[[str], requests.Response]


def _get(url: str, session: requests.Session | None = None, tries: int = 4) -> requests.Response:
    s = session or requests
    for attempt in range(tries):
        try:
            r = s.get(url, timeout=60)
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempt < tries - 1:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"unreachable: {url}")


def fetch_history(setid: str, get: Getter) -> list[dict]:
    """All versions, newest first: [{'spl_version': int, 'published_date': str}, ...]."""
    out, url = [], HISTORY.format(setid=setid) + "?pagesize=100"
    while url and url != "null":
        j = get(url).json()
        out.extend(j.get("data", {}).get("history", []))
        url = j.get("metadata", {}).get("next_page_url")
    return sorted(out, key=lambda h: -int(h["spl_version"]))


def xml_from_zip(data: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".xml")]
        if not names:
            raise ValueError("no XML in SPL zip")
        return z.read(names[0])


def fetch_version_xml(setid: str, version: int | str, get: Getter) -> bytes:
    return xml_from_zip(get(VERSION_ZIP.format(setid=setid, version=version)).content)


def pick_labels(con: sqlite3.Connection, n: int) -> list[tuple]:
    """Deterministic pick: Rx labels whose stored latest version > 1 (so history exists).

    Labels whose brand/generic name is unique in the DB come first: a question about
    "naproxen" is ambiguous when ten naproxen labels are stored, so those make poor G4 items.
    """
    rows = con.execute(
        "SELECT set_id, MAX(CAST(version AS INTEGER)) v, brand, generic, rx_otc FROM labels "
        "GROUP BY set_id HAVING v > 1 ORDER BY set_id").fetchall()
    count = Counter((r[2] or "").lower() for r in rows)
    gcount = Counter((r[3] or "").lower() for r in rows)
    rows.sort(key=lambda r: (count[(r[2] or "").lower()] > 1 and gcount[(r[3] or "").lower()] > 1, r[0]))
    return rows[: n * 2]  # spares, in case some have no usable older version


def ingest_history(con: sqlite3.Connection, n_labels: int = 60, per_label: int = 2,
                   get: Getter | None = None, sleep: float = 0.2, log=print) -> Counter:
    """For up to `n_labels` labels, store up to `per_label` older versions each."""
    if get is None:
        sess = requests.Session()
        get = lambda u: _get(u, sess)  # noqa: E731
    stats: Counter = Counter()
    for set_id, latest, brand, generic, rx_otc in pick_labels(con, n_labels):
        if stats["labels"] >= n_labels:
            break
        try:
            hist = fetch_history(set_id, get)
        except Exception as e:
            stats["history_error"] += 1
            log(f"history {set_id}: {e}")
            continue
        older = [h for h in hist if int(h["spl_version"]) < int(latest)][:per_label]
        got = 0
        for h in older:
            try:
                lab = parse_spl(fetch_version_xml(set_id, h["spl_version"], get),
                                rx_otc=rx_otc, brand=brand, generic=generic)
            except Exception as e:
                stats["version_error"] += 1
                log(f"version {set_id} v{h['spl_version']}: {e}")
                continue
            if lab.set_id != set_id or lab.version != str(h["spl_version"]) or not lab.sections:
                stats["version_mismatch"] += 1
                continue
            res = upsert_label(con, lab)
            stats[res] += 1
            got += res in ("inserted", "unchanged")
            time.sleep(sleep)
        if got:
            stats["labels"] += 1
        con.commit()
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="labellens.ingest.dailymed")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--labels", type=int, default=60)
    p.add_argument("--per-label", type=int, default=2)
    a = p.parse_args(argv)
    con = connect(a.db)
    stats = ingest_history(con, a.labels, a.per_label)
    set_meta(con, "history_source", "dailymed")
    set_meta(con, "history_ingested_at", datetime.now(timezone.utc).isoformat())
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
    print(f"{dict(stats)} -> {a.db} now has {n} label versions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
