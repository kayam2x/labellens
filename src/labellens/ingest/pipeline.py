from __future__ import annotations

import sqlite3
from collections import Counter
from typing import Iterable

from .parse import is_rx, parse_record
from .store import upsert_label


def ingest_records(con: sqlite3.Connection, records: Iterable[dict], limit: int | None = None,
                   rx_only: bool = True) -> Counter:
    """Parse + store records. Stops after `limit` Rx labels are seen."""
    stats: Counter = Counter()
    for rec in records:
        if rx_only and not is_rx(rec):
            stats["skipped_non_rx"] += 1
            continue
        lab = parse_record(rec)
        if lab is None:
            stats["skipped_invalid"] += 1
            continue
        stats[upsert_label(con, lab)] += 1
        stats["seen"] += 1
        if stats["seen"] % 100 == 0:
            con.commit()
        if limit and stats["seen"] >= limit:
            break
    con.commit()
    return stats
