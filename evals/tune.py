"""Answer-level eval + abstention tuning with a held-out split.

python -m evals.tune collect --llm ollama:qwen2.5:3b --per-cat 10   # runs the LLM once per question
python -m evals.tune report                                        # tunes on half, reports on the other

`collect` samples every G5 item plus --per-cat items from each of G1-G4 (seeded), runs the
hybrid_rerank + Answerer pipeline once per question with abstention gates OFF
(min_score=None, verifier threshold 0, max_drop_rate 1.0) and stores the raw material
(top retrieval score, NOT_FOUND, per-sentence verifier scores and citations) in
evals/answers_raw.jsonl. It resumes if interrupted.

`report` splits the sample 50/50 stratified by category (sha1 of id), grid-searches
LABELLENS_MIN_SCORE, LABELLENS_SUPPORT_THRESHOLD and max_drop_rate on the TUNE half only
(objective: balanced abstention accuracy = mean of answer rate on answerable and refusal rate on
G5; ties -> higher citation precision), then applies the chosen values unchanged to the TEST half.
Gates are replayed exactly as Answerer.stream applies them, so the replay equals a live run with
those settings (the LLM output does not depend on the gates).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from . import metrics as M
from .schema import load_golden

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "answers_raw.jsonl"
_SRC = ROOT.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def sample(items, per_cat: int, seed: int = 11):
    rng = random.Random(seed)
    out = [i for i in items if i.category == "G5"]
    for c in ("G1", "G2", "G3", "G4"):
        pool = [i for i in items if i.category == c]
        out += rng.sample(pool, min(per_cat, len(pool)))
    return out


def collect(a):
    from labellens.answer import Answerer
    from labellens.answer.llm import OllamaLLM, StubLLM
    from labellens.answer.verify import get_scorer
    from labellens.retrieve import retrieve
    from labellens.retrieve.core import get_index
    from .run import ollama_up

    if a.llm.startswith("ollama") and ollama_up():
        llm = OllamaLLM(model=a.llm.split(":", 1)[1] if ":" in a.llm else None, timeout=300)
    else:
        print("ollama unavailable; using StubLLM", file=sys.stderr)
        llm = StubLLM()
    index = get_index()
    scorer, _ = get_scorer()
    ans = Answerer(llm=llm, retrieve_fn=lambda q, **kw: retrieve(q, k=kw.get("k", 8), filters=kw.get("filters"),
                                                                 mode="hybrid_rerank", index=index),
                   min_score=None, max_drop_rate=1.0, scorer=scorer, threshold=0.0,
                   scope=None)   # collect the model's raw behaviour; the scope gate is replayed in report
    done = set()
    if RAW.exists():
        done = {json.loads(l)["id"] for l in RAW.read_text().splitlines() if l.strip()}
    todo = [i for i in sample(load_golden(a.golden), a.per_cat) if i.id not in done]
    print(f"{len(done)} done, {len(todo)} to go, llm={llm.name}, embedder={index.embedder.name}", file=sys.stderr)
    with RAW.open("a") as f:
        for n, it in enumerate(todo, 1):
            t0 = time.time()
            try:
                r = ans.ask(it.question)
            except Exception as e:   # Ollama 500 / read timeout: record as an abstention, flagged
                print(f"error on {it.id}: {e!r}", file=sys.stderr)
                f.write(json.dumps({"id": it.id, "category": it.category, "answerable": it.answerable,
                                    "gold": it.gold, "question": it.question, "llm": llm.name,
                                    "embedder": index.embedder.name, "top_score": None, "retrieved": [],
                                    "raw_answer": "", "not_found": False, "error": repr(e),
                                    "verification": [], "latency_ms": int((time.time() - t0) * 1000),
                                    "tokens": {"prompt": 0, "completion": 0}}) + "\n")
                f.flush()
                continue
            row = {"id": it.id, "category": it.category, "answerable": it.answerable, "gold": it.gold,
                   "question": it.question, "llm": llm.name, "embedder": index.embedder.name,
                   "top_score": max((x["score"] for x in r["retrieved"]), default=None),
                   "retrieved": r["retrieved"], "raw_answer": r["raw_answer"],
                   "not_found": r["abstain_reason"] == "model_not_found",
                   "repaired": r.get("repaired", False),
                   "verification": r["verification"], "latency_ms": r["latency_ms"], "tokens": r["tokens"]}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{n}/{len(todo)}] {it.category} {time.time() - t0:.0f}s nf={row['not_found']}", file=sys.stderr)


def split(rows):
    def h(r):
        return hashlib.sha1(r["id"].encode()).hexdigest()
    tune, test = [], []
    for c in sorted({r["category"] for r in rows}):
        rs = sorted((r for r in rows if r["category"] == c), key=h)
        tune += rs[::2]
        test += rs[1::2]
    return tune, test


def section_gate_ok(question, sections):
    """Mirror of labellens.answer.pipeline.section_ok on stored section codes."""
    from labellens.answer.pipeline import SECTION_GATES
    for pat, ok in SECTION_GATES:
        if pat.search(question or "") and not any((s or "").strip().lower() in ok for s in sections):
            return False
    return True


_SCOPE = {}


def scope_gate():
    """The deployed ScopeGate, built from the corpus DB (None if the DB is absent). It sees no chunk
    text here, so the replay is slightly stricter than the live gate (which spares words found in
    the retrieved text); the live gate can only refuse less often."""
    if "g" not in _SCOPE:
        from labellens.answer.scope import ScopeGate
        import os
        _SCOPE["g"] = ScopeGate.from_db(os.getenv("LABELLENS_DB", str(ROOT.parent / "data" / "labellens.db")))
    return _SCOPE["g"] if not _SCOPE.get("off") else None


def replay(r, min_score, t, mdr):
    """Same gates, same order as Answerer.stream. Returns (abstained, citations)."""
    g = scope_gate()
    if g is not None and g.check(r.get("question", ""), []):
        return True, []
    if not r["retrieved"] or (min_score is not None and r["top_score"] < min_score):
        return True, []
    if r["not_found"] or not r["raw_answer"] or "NOT_FOUND" in r["raw_answer"]:
        return True, []
    sents = r["verification"]
    kept = [s for s in sents if s["cited"] and s["score"] >= t]
    drop = 1 - len(kept) / len(sents) if sents else 1.0
    if not kept or drop > mdr:
        return True, []
    used = sorted({n for s in kept for n in s["cited"]})
    if not section_gate_ok(r.get("question", ""), [r["retrieved"][n - 1].get("section") for n in used
                                                   if 1 <= n <= len(r["retrieved"])]):
        return True, []
    return False, [r["retrieved"][n - 1] for n in used if 1 <= n <= len(r["retrieved"])]


def score(rows, ms, t, mdr):
    ab, cp, ans_ok, ref_ok, by = [], [], [], [], {}
    for r in rows:
        a, cits = replay(r, ms, t, mdr)
        ok = M.abstention_correct(a, r["answerable"])
        ab.append(ok)
        by.setdefault(r["category"], []).append(float(ok))
        (ans_ok if r["answerable"] else ref_ok).append(float(ok))
        if r["answerable"] and not a:
            cp.append(M.citation_precision(cits, r["gold"]))
    return {"n": len(rows), "abstention_accuracy": M.mean([float(x) for x in ab]),
            "balanced_accuracy": (M.mean(ans_ok) + M.mean(ref_ok)) / 2 if ans_ok and ref_ok else None,
            "answer_rate_answerable": M.mean(ans_ok), "refusal_rate_g5": M.mean(ref_ok),
            "citation_precision": M.mean(cp), "n_answered": len(cp),
            "by_cat": {c: M.mean(v) for c, v in sorted(by.items())}}


def split_ids(golden: str, per_cat: int = 10):
    """The tune/test split over the FULL planned sample, so a partial collection keeps every
    question in the half it was assigned to (splitting only the collected rows would move them)."""
    planned = [{"id": i.id, "category": i.category} for i in sample(load_golden(golden), per_cat)]
    tune, test = split(planned)
    return {r["id"] for r in tune}, {r["id"] for r in test}


def report(a):
    rows = [json.loads(l) for l in RAW.read_text().splitlines() if l.strip()]
    tune_ids, test_ids = split_ids(a.golden, a.per_cat)
    tune = [r for r in rows if r["id"] in tune_ids]
    test = [r for r in rows if r["id"] in test_ids]
    default = (None, 0.6, 0.5)
    complete = len(tune) == len(tune_ids)
    if complete:
        tops = sorted({r["top_score"] for r in tune if r["top_score"] is not None})
        ms_c = [None] + [(x + y) / 2 for x, y in zip(tops, tops[1:])]
        grid = [(ms, t, mdr) for ms in ms_c for t in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8) for mdr in (0.25, 0.5, 0.75, 1.0)]
        best = max(grid, key=lambda g: (round(score(tune, *g)["balanced_accuracy"], 6),
                                        score(tune, *g)["citation_precision"] or 0))
    else:   # tuning on a partial half would be fitting to whichever questions happened to finish
        best = default
    out = {"llm": rows[0]["llm"], "embedder": rows[0]["embedder"], "n": len(rows),
           "n_planned": len(tune_ids) + len(test_ids), "n_tune": len(tune), "n_test": len(test),
           "collected": {"tune": {c: sum(r["category"] == c for r in tune) for c in sorted({r["category"] for r in rows})},
                         "test": {c: sum(r["category"] == c for r in test) for c in sorted({r["category"] for r in rows})}},
           "tuned": complete,
           "chosen": {"LABELLENS_MIN_SCORE": best[0], "LABELLENS_SUPPORT_THRESHOLD": best[1], "max_drop_rate": best[2]},
           "tune": score(tune, *best) if tune else None, "test": score(test, *best) if test else None,
           "test_defaults": score(test, *default) if test else None,
           "all_g5_defaults": score([r for r in rows if not r["answerable"]], *default),
           "latency_ms": {"p50": M.percentile([r["latency_ms"] for r in rows], 50),
                          "p95": M.percentile([r["latency_ms"] for r in rows], 95)},
           "tokens_per_query": M.mean([r["tokens"]["prompt"] + r["tokens"]["completion"] for r in rows]),
           "verifier_support_raw": M.mean([sum(s["score"] >= best[1] and bool(s["cited"]) for s in r["verification"]) / len(r["verification"])
                                           for r in rows if r["verification"]]),
           "not_found_rate": {"answerable": M.mean([float(r["not_found"]) for r in rows if r["answerable"]]),
                              "test_answerable": M.mean([float(r["not_found"]) for r in test if r["answerable"]]),
                              "G5": M.mean([float(r["not_found"]) for r in rows if not r["answerable"]])},
           "repaired": sum(bool(r.get("repaired")) for r in rows),
           "errors": sum(bool(r.get("error")) for r in rows)}
    (ROOT / "tune_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--golden", default=str(ROOT / "golden.jsonl"))
    c.add_argument("--llm", default="ollama:qwen2.5:3b")
    c.add_argument("--per-cat", type=int, default=10)
    r = sub.add_parser("report")
    r.add_argument("--golden", default=str(ROOT / "golden.jsonl"))
    r.add_argument("--per-cat", type=int, default=10)
    a = ap.parse_args(argv)
    collect(a) if a.cmd == "collect" else report(a)


if __name__ == "__main__":
    main()
