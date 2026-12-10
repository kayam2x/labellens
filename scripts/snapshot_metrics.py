"""Write web/lib/metrics.snapshot.json from the tracked files in evals/.

Same shape as GET /metrics, minus runtime stats, so the static GitHub Pages build needs no API.
Every number in the snapshot is copied from evals/; nothing is computed or rounded here.
The bulky per_question array (about 3 MB, unused by the page) is left out.
"""
from __future__ import annotations
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ANSWERS_V2_FILE = "report_7b_v2.txt"   # keep in step with src/labellens/api/app.py


def _json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def build() -> dict:
    ev = REPO / "evals"
    md = ev / "results.md"
    evals = _json(ev / "results.json")
    if isinstance(evals, dict):
        evals = {k: v for k, v in evals.items() if k != "per_question"}
    v2 = _json(ev / ANSWERS_V2_FILE)
    return {
        "runtime": {"queries": 0, "abstain_rate": None, "latency_ms_p50": None, "latency_ms_p95": None},
        "evals": evals,
        "evals_markdown": md.read_text() if md.exists() else None,
        "answers": None,
        "answers_v2": v2,
        "answers_v2_file": ANSWERS_V2_FILE if v2 else None,
    }


if __name__ == "__main__":
    snap = build()
    if snap["evals"] is None or snap["answers_v2"] is None:
        raise SystemExit("evals/results.json or evals/report_7b_v2.txt is missing or unreadable")
    out = REPO / "web" / "lib" / "metrics.snapshot.json"
    out.write_text(json.dumps(snap, indent=1) + "\n")
    print(f"wrote {out.relative_to(REPO)}")
