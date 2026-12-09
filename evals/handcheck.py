"""Blind hand-check sheet: evals/handcheck.csv (+ evals/handcheck_key.csv). No model runs.

python -m evals.handcheck            # needs evals/answers_raw_full.jsonl from `make eval-full`

40 rows, shuffled together so the grader cannot tell the kinds apart:
  30 answered questions drawn from the fresh answerable pool (answerable questions NOT in the
     earlier 100-sample, i.e. not in answers_raw.jsonl)
  10 answered questions drawn from the new unanswerable set (golden_g5_new.jsonl), i.e. questions
     that should have been refused but got an answer. If fewer than 10 were answered, all of them
     are included and the shortfall is printed (that is good news, not a bug).
"Answered" means not abstained at the deployed thresholds (0.6 / 0.5, no min score), the same
replay the reports use. Nothing is tuned.

handcheck.csv has no gold answer, no gold sections and no group label; rows are numbered hc-01...
so the ids do not give the kind away. handcheck_key.csv maps row -> id, group, category; open it
only after grading.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from .tune import FULL_RAW, G5_NEW, RAW, read_rows, replay
from .schema import load_golden

ROOT = Path(__file__).resolve().parent
DEFAULTS = (None, 0.6, 0.5)
SEED = 20261210
N_FRESH, N_G5 = 30, 10
HEADER = ["row", "question", "answer", "citations", "answer_correct", "citations_support", "notes"]
KEY_HEADER = ["row", "id", "group", "category"]


def load_chunks(path, wanted: set[str]) -> dict[str, dict]:
    out = {}
    with open(path) as f:
        for line in f:
            if not wanted - out.keys():
                break
            c = json.loads(line)
            if c["chunk_id"] in wanted:
                out[c["chunk_id"]] = c
    return out


def answer_text(r, t) -> str:
    """The answer as shown to a user: the sentences that survive the gate, with their [n] markers."""
    kept = [s for s in r["verification"] if s["cited"] and s["score"] >= t]
    return " ".join(f'{s["sentence"].strip()} {"".join(f"[{n}]" for n in s["cited"])}' for s in kept)


def select(rows, old_ids, g5_new_ids, thresholds=DEFAULTS, seed=SEED, n_fresh=N_FRESH, n_g5=N_G5):
    """Seeded picks. Returns (fresh, g5) lists of (row, citations)."""
    fresh_pool, g5_pool = [], []
    for r in sorted(rows, key=lambda r: r["id"]):
        if r.get("error"):
            continue
        if r["id"] in g5_new_ids:
            abstained, cits = replay(r, *thresholds)
            if not abstained:
                g5_pool.append((r, cits))
        elif r["answerable"] and r["id"] not in old_ids:
            abstained, cits = replay(r, *thresholds)
            if not abstained:
                fresh_pool.append((r, cits))
    rng = random.Random(seed)
    if len(fresh_pool) < n_fresh:
        raise SystemExit(f"only {len(fresh_pool)} fresh answered questions, need {n_fresh}")
    fresh = rng.sample(fresh_pool, n_fresh)
    g5 = rng.sample(g5_pool, min(n_g5, len(g5_pool)))
    return fresh, g5, len(g5_pool)


def build(rows, old_ids, g5_new_ids, chunks_path, thresholds=DEFAULTS, seed=SEED):
    fresh, g5, n_g5_answered = select(rows, old_ids, g5_new_ids, thresholds, seed)
    picks = [("answerable", p) for p in fresh] + [("unanswerable", p) for p in g5]
    random.Random(seed + 1).shuffle(picks)
    chunks = load_chunks(chunks_path, {c["chunk_id"] for _, (_, cits) in picks for c in cits})
    sheet, key = [], []
    for k, (group, (r, cits)) in enumerate(picks, 1):
        row = f"hc-{k:02d}"
        cit_txt = []
        for c in cits:
            ch = chunks.get(c["chunk_id"], {})
            cit_txt.append(f'[{c["n"]}] {", ".join(ch.get("drug_names") or [])} | {ch.get("section_title", c["section"])} '
                           f'(set {c["set_id"]}, v{c["version"]})\n{ch.get("text", "<chunk text missing>")}')
        sheet.append({"row": row, "question": r["question"], "answer": answer_text(r, thresholds[1]),
                      "citations": "\n\n".join(cit_txt), "answer_correct": "", "citations_support": "", "notes": ""})
        key.append({"row": row, "id": r["id"], "group": group, "category": r["category"]})
    return sheet, key, n_g5_answered


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(FULL_RAW))
    ap.add_argument("--old-raw", default=str(RAW), help="the earlier sample; its ids are excluded")
    ap.add_argument("--g5-new", default=str(G5_NEW))
    ap.add_argument("--chunks", default=str(ROOT.parent / "data" / "index" / "chunks.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "handcheck.csv"))
    ap.add_argument("--key", default=str(ROOT / "handcheck_key.csv"))
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    if not Path(a.raw).exists():
        raise SystemExit(f"{a.raw} does not exist yet; run `make eval-full` first")
    rows = read_rows(a.raw)
    old_ids = {r["id"] for r in read_rows(a.old_raw)}
    g5_ids = {i.id for i in load_golden(a.g5_new)}
    sheet, key, n_ans = build(rows, old_ids, g5_ids, a.chunks, seed=a.seed)
    write_csv(a.out, HEADER, sheet)
    write_csv(a.key, KEY_HEADER, key)
    n_g5 = sum(k["group"] == "unanswerable" for k in key)
    print(f"wrote {len(sheet)} rows to {a.out}; unanswerable questions that got an answer: {n_ans} of "
          f"{len(g5_ids)} (included {n_g5})", file=sys.stderr)


if __name__ == "__main__":
    main()
