"""Audit replay: held-out numbers from stored rows, written to evals/audit_replay.json.

    taskpolicy -b python -m evals.audit_replay

CPU only, no generation model. Replays evals/answers_raw.jsonl with tune.py / bootstrap.py
functions on the test half. Never overwrites an existing result file (issue #6).
Spec: docs/spec-audit-numbers.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import tune
from .bootstrap import bootstrap_ci

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "audit_replay.json"
PROVENANCE_NOTE = (
    "g2-0107 and g5-0044, both in the test half, were viewed during T3 verifier debugging (branch feat/verifier-rules); that debugging led to the generic /day unit rule. Test-half provenance is therefore not fully blind for those two questions. These replay numbers come from stored rows and were not recomputed after that debugging.")
CHOSEN = (None, 0.0, 0.5)    # chosen on the tune half in report_7b_v2.txt
DEFAULTS = (None, 0.6, 0.5)  # deployed defaults
N_RESAMPLES, SEED = 10_000, 20261209


def run_config(rows, thr, gate_on):
    tune._SCOPE["off"] = not gate_on
    g5 = [r for r in rows if not r["answerable"]]
    ans = [r for r in rows if r["answerable"]]
    refused = sum(tune.replay(r, *thr)[0] for r in g5)
    answered = [r for r in ans if not tune.replay(r, *thr)[0]]
    kept_scores = [s["score"] for r in answered for s in r["verification"]
                   if s["cited"] and s["score"] >= thr[1]]
    return {
        "scope_gate": "on" if gate_on else "off",
        "refusals_of_unanswerable": {"count": refused, "n": len(g5)},
        "answered_of_answerable": {"count": len(answered), "n": len(ans)},
        "kept_sentences": {
            "n": len(kept_scores),
            "n_answered_questions": len(answered),
            "exactly_0.0": sum(x == 0.0 for x in kept_scores),
            "below_0.6": sum(x < 0.6 for x in kept_scores),
        },
        "score": tune.score(rows, *thr),
    }


def main():
    if OUT.exists():
        raise SystemExit(f"refusing: {OUT.name} exists; never overwrite a result file (issue #6)")
    rows_all = tune.read_rows(tune.RAW)
    _, test_ids = tune.split_ids(str(ROOT / "golden.jsonl"))
    rows = [r for r in rows_all if r["id"] in test_ids]
    if len(rows) != len(test_ids):
        raise SystemExit(f"test half incomplete: {len(rows)} of {len(test_ids)} rows")
    if tune.scope_gate() is None:
        raise SystemExit("scope gate unavailable (corpus DB missing): refusing to report gate-on numbers")
    out = {"source": "evals/answers_raw.jsonl", "llm": rows[0]["llm"], "embedder": rows[0]["embedder"],
           "split": "test half", "provenance_note": PROVENANCE_NOTE, "n_questions": len(rows),
           "thresholds_chosen": {"min_score": CHOSEN[0], "support": CHOSEN[1], "max_drop_rate": CHOSEN[2]},
           "thresholds_defaults": {"min_score": DEFAULTS[0], "support": DEFAULTS[1], "max_drop_rate": DEFAULTS[2]}}
    for name, thr in (("chosen", CHOSEN), ("defaults", DEFAULTS)):
        for gate_on in (True, False):
            out[f"{name}_gate_{'on' if gate_on else 'off'}"] = run_config(rows, thr, gate_on)
    tune._SCOPE["off"] = False   # bootstrap with the deployed gate on
    out["bootstrap_chosen_gate_on"] = bootstrap_ci(rows, [r["id"] for r in rows], CHOSEN, N_RESAMPLES, SEED)
    out["bootstrap_defaults_gate_on"] = bootstrap_ci(rows, [r["id"] for r in rows], DEFAULTS, N_RESAMPLES, SEED)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    sys.exit(main())
