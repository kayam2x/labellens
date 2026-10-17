"""python -m labellens.index [--db data/labellens.db] [--out data/index]"""
import argparse
import json

from .store import DEFAULT_DB, DEFAULT_INDEX_DIR, build_index


def main(argv=None):
    ap = argparse.ArgumentParser(prog="labellens-index")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--out", default=DEFAULT_INDEX_DIR)
    a = ap.parse_args(argv)
    idx = build_index(a.db, a.out)
    print(json.dumps({"chunks": len(idx.chunks), "embedder": idx.embedder.name, "out": a.out}))


if __name__ == "__main__":
    main()
