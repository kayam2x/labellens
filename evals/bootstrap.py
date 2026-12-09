"""Bootstrap confidence intervals for the answer-level numbers.

    from evals.bootstrap import bootstrap_ci
    bootstrap_ci(rows, ids)          # rows from a raw file, ids = any list of question ids

Percentile 95% intervals, 10,000 resamples, fixed seed. Balanced accuracy is the mean of the answer
rate on answerable questions and the refusal rate on unanswerable ones, and each of those two groups
is resampled on its own (so every resample keeps the same number of each kind). Citation precision
is resampled over the answered answerable questions only. Thresholds are explicit arguments
(default: the deployed ones) and nothing here tunes anything.
"""
from __future__ import annotations

import numpy as np

from . import metrics as M
from .tune import replay

DEFAULTS = (None, 0.6, 0.5)   # (min_score, support threshold, max_drop_rate), as deployed
N_RESAMPLES = 10_000
SEED = 20261209


def outcomes(rows, ids, thresholds=DEFAULTS):
    """Per-question results for `ids` at fixed thresholds: (answerable, abstained, citation precision)."""
    by = {r["id"]: r for r in rows}
    missing = [i for i in ids if i not in by]
    if missing:
        raise KeyError(f"ids not in rows: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    out = []
    for i in dict.fromkeys(ids):   # a repeated id is one question
        r = by[i]
        abstained, cits = replay(r, *thresholds)
        cp = M.citation_precision(cits, r["gold"]) if r["answerable"] and not abstained else None
        out.append((bool(r["answerable"]), abstained, cp))
    return out


def _interval(samples, point, n, alpha):
    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n": n}


def _empty(n):
    return {"point": None, "lo": None, "hi": None, "n": n}


def bootstrap_ci(rows, ids, thresholds=DEFAULTS, n_resamples=N_RESAMPLES, seed=SEED, alpha=0.05):
    res = outcomes(rows, ids, thresholds)
    ans = np.array([float(not ab) for a, ab, _ in res if a])          # answered an answerable question
    ref = np.array([float(ab) for a, ab, _ in res if not a])          # refused an unanswerable one
    cps = np.array([cp for a, ab, cp in res if a and not ab and cp is not None])
    rng = np.random.default_rng(seed)

    def draw(x):
        return x[rng.integers(0, len(x), size=(n_resamples, len(x)))].mean(axis=1)

    a_s = draw(ans) if len(ans) else None
    r_s = draw(ref) if len(ref) else None
    c_s = draw(cps) if len(cps) else None
    out = {"thresholds": {"min_score": thresholds[0], "support": thresholds[1], "max_drop_rate": thresholds[2]},
           "n_resamples": n_resamples, "seed": seed, "n_questions": len(res)}
    out["answer_rate_answerable"] = _interval(a_s, float(ans.mean()), len(ans), alpha) if a_s is not None else _empty(0)
    out["refusal_rate_unanswerable"] = _interval(r_s, float(ref.mean()), len(ref), alpha) if r_s is not None else _empty(0)
    if a_s is not None and r_s is not None:
        out["balanced_accuracy"] = _interval((a_s + r_s) / 2, float((ans.mean() + ref.mean()) / 2),
                                             len(ans) + len(ref), alpha)
    else:
        out["balanced_accuracy"] = _empty(len(ans) + len(ref))
    out["citation_precision"] = _interval(c_s, float(cps.mean()), len(cps), alpha) if c_s is not None else _empty(0)
    return out


def main(argv=None):
    import argparse
    import json
    from .tune import RAW, read_rows, split_ids

    ap = argparse.ArgumentParser(description="bootstrap CIs over a rows file (no model runs)")
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--ids", help="file with one question id per line (default: every row)")
    ap.add_argument("--half", choices=["tune", "test"], help="restrict to the tune or test half of the sample")
    ap.add_argument("--full", action="store_true", help="with --half: split over the full 360-question plan")
    ap.add_argument("--golden", default=str(RAW.parent / "golden.jsonl"))
    a = ap.parse_args(argv)
    rows = read_rows(a.raw)
    ids = [r["id"] for r in rows]
    if a.ids:
        ids = [l.strip() for l in open(a.ids) if l.strip()]
    if a.half:
        tune_ids, test_ids = split_ids(a.golden, full=a.full)
        keep = tune_ids if a.half == "tune" else test_ids
        ids = [i for i in ids if i in keep]
    print(json.dumps(bootstrap_ci(rows, ids), indent=2))


if __name__ == "__main__":
    main()
