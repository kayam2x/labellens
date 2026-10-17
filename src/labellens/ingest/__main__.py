"""CLI: python -m labellens.ingest --subset 500 | --full  [--source api|bulk|file]"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import fetch
from .pipeline import ingest_records
from .store import DEFAULT_DB, connect, set_meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="labellens.ingest")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--subset", type=int, default=500, help="number of Rx labels (default 500)")
    g.add_argument("--full", action="store_true", help="all Rx labels from every bulk part")
    p.add_argument("--source", choices=["api", "bulk", "file"], default=None,
                   help="api (default for --subset), bulk (default for --full), or file")
    p.add_argument("--file", type=Path, help="local openFDA JSON/JSONL/zip for --source file")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--bulk-parts", type=int, default=1)
    a = p.parse_args(argv)

    source = a.source or ("file" if a.file else "bulk" if a.full else "api")
    limit = None if a.full else a.subset
    if source == "file":
        if not a.file:
            p.error("--source file needs --file")
        records = fetch.iter_file(a.file)
    elif source == "bulk":
        records = fetch.iter_bulk(a.db.parent / "raw", parts=13 if a.full else a.bulk_parts)
    else:
        records = fetch.iter_api(limit or 25000)

    con = connect(a.db)
    try:
        stats = ingest_records(con, records, limit=limit)
    except Exception as e:  # network blocked, etc.
        print(f"ingest failed: {e}", file=sys.stderr)
        return 1
    set_meta(con, "source", str(a.file) if source == "file" else source)
    set_meta(con, "ingested_at", datetime.now(timezone.utc).isoformat())
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
    print(f"{dict(stats)} -> {a.db} now has {n} label versions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
