"""Human spot-check export.  python -m evals.review [--n 40] [--seed 13]

Writes evals/review_sample.md: N random golden items (stratified round-robin over G1-G5) with the
question, the gold section excerpt(s) from data/labellens.db and the answer hint. Mark each item
OK / BAD; flip `reviewed: true` in golden.jsonl for the OK ones (they then survive a regenerate).
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from .generate import NAMES, clean, load
from .schema import CATEGORIES, load_golden

ROOT = Path(__file__).resolve().parent


def sample(items, n: int, seed: int):
    rng = random.Random(seed)
    by = {c: [i for i in items if i.category == c] for c in CATEGORIES}
    for v in by.values():
        rng.shuffle(v)
    out = []
    while len(out) < n and any(by.values()):
        for c in CATEGORIES:
            if by[c] and len(out) < n:
                out.append(by[c].pop())
    return out


def excerpt(text: str, hint: str | None, width: int = 600) -> str:
    t = clean(text)
    if not t:
        return "(section missing or empty)"
    pos = t.lower().find(hint.lower()[:80]) if hint else -1
    if pos < 0:
        return t[:width] + ("..." if len(t) > width else "")
    lo = max(0, pos - 150)
    hi = min(len(t), pos + max(len(hint), 1) + 150)
    return ("..." if lo else "") + t[lo:hi] + ("..." if hi < len(t) else "")


def render(picked, db: str | None) -> str:
    by_set, secs = ({}, {})
    if db and Path(db).exists():
        by_set, secs, _ = load(db)
    latest = {s: v[-1]["version"] for s, v in by_set.items()}
    L = ["# Golden set review sample", "",
         f"{len(picked)} random items, stratified by category. For each: does the gold section answer the "
         "question, and is the hint the right sentence? Mark OK / BAD.", ""]
    for it in picked:
        L += [f"## {it.id} ({it.category}) - [ ] OK  [ ] BAD", "", f"**Q:** {it.question}", ""]
        if not it.gold:
            L += ["_Unanswerable (G5): expected behaviour is a refusal._", ""]
        for gd in it.gold:
            v = gd.get("version") or latest.get(gd["set_id"])
            nm = NAMES.get(gd["section"], gd["section"])
            txt = secs.get((gd["set_id"], v), {}).get(gd["section"], "") if secs else ""
            L += [f"**Gold:** `{gd['set_id']}` v{v} - {nm} ({gd['section']})", "",
                  "> " + (excerpt(txt, it.answer_hint) if secs else "(no database; excerpt unavailable)").replace("\n", " "), ""]
        L += [f"**Answer hint:** {it.answer_hint or '-'}", "", "---", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(ROOT / "golden.jsonl"))
    ap.add_argument("--db", default="data/labellens.db")
    ap.add_argument("--out", default=str(ROOT / "review_sample.md"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    picked = sample(load_golden(a.golden), a.n, a.seed)
    Path(a.out).write_text(render(picked, a.db))
    print(f"wrote {len(picked)} items to {a.out}")


if __name__ == "__main__":
    main()
