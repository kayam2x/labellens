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

Full run (--full): `collect --full` runs ALL golden questions plus evals/golden_g5_new.jsonl (360
questions) with qwen2.5:7b-instruct into evals/answers_raw_full.jsonl, never into answers_raw.jsonl.
It needs Ollama (no StubLLM fallback), takes a lock so only one model job runs at a time, and resumes
by skipping ids already done (an errored id is retried; the last row per id wins). Start it with
`make eval-full`, which wraps it in `taskpolicy -b`. `report --raw PATH --out PATH` reads another
rows file and writes another results file; the defaults leave answers_raw.jsonl and
tune_results.json alone.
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
FULL_RAW = ROOT / "answers_raw_full.jsonl"
G5_NEW = ROOT / "golden_g5_new.jsonl"
FULL_LLM = "ollama:qwen2.5:7b-instruct"
LOCK = ROOT / ".collect.lock"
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


def read_rows(path) -> list[dict]:
    """Rows of a raw file; the last row per id wins, so a retried error supersedes the failed row."""
    by: dict[str, dict] = {}
    p = Path(path)
    if p.exists():
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                by[r["id"]] = r
    return list(by.values())


def full_items(golden, g5_new=G5_NEW):
    """Every golden question plus the new unanswerable set. The two must not overlap."""
    base, new = load_golden(golden), load_golden(g5_new)
    ids = {i.id for i in base}
    qs = {i.question.strip().lower() for i in base}
    for i in new:
        if i.id in ids or i.question.strip().lower() in qs:
            raise ValueError(f"{i.id}: overlaps the existing golden set")
    return base + new


def planned(golden, per_cat: int, full: bool = False, g5_new=G5_NEW):
    return full_items(golden, g5_new) if full else sample(load_golden(golden), per_cat)


def _take_lock():
    """One model job at a time, across every output file. Returns the open handle (keep it alive)."""
    import fcntl
    h = LOCK.open("w")
    try:
        fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another collect is already running ({LOCK}); one model job at a time")
    return h


def collect(a):
    out = Path(a.out) if a.out else (FULL_RAW if a.full else RAW)
    if a.full and out.resolve() == RAW.resolve():
        raise SystemExit("refusing: --full must not write answers_raw.jsonl")
    llm_name = a.llm or (FULL_LLM if a.full else "ollama:qwen2.5:3b")
    _lock = _take_lock()   # noqa: F841  (held until the process exits)
    from labellens.answer import Answerer
    from labellens.answer.llm import OllamaLLM, StubLLM
    from labellens.answer.verify import get_scorer
    from labellens.retrieve import retrieve
    from labellens.retrieve.core import get_index
    from .run import ollama_up

    if llm_name.startswith("ollama") and ollama_up():
        llm = OllamaLLM(model=llm_name.split(":", 1)[1] if ":" in llm_name else None, timeout=300)
    elif a.full:
        raise SystemExit("ollama unreachable or --llm is not ollama:*; --full never falls back to StubLLM")
    else:
        print("ollama unavailable; using StubLLM", file=sys.stderr)
        llm = StubLLM()
    index = get_index()
    scorer, _ = get_scorer()
    ans = Answerer(llm=llm, retrieve_fn=lambda q, **kw: retrieve(q, k=kw.get("k", 8), filters=kw.get("filters"),
                                                                 mode="hybrid_rerank", index=index),
                   min_score=None, max_drop_rate=1.0, scorer=scorer, threshold=0.0,
                   scope=None)   # collect the model's raw behaviour; the scope gate is replayed in report
    existing = read_rows(out)
    if any(r["llm"] != llm.name for r in existing):
        raise SystemExit(f"{out.name} holds rows from a different model; runs are never mixed")
    done = {r["id"] for r in existing if not r.get("error")}   # errored ids are retried
    items = planned(a.golden, a.per_cat, a.full, a.g5_new)
    if a.full:
        random.Random(11).shuffle(items)   # a partial run is then a representative slice
    todo = [i for i in items if i.id not in done]
    print(f"{len(done)} done, {len(todo)} to go, llm={llm.name}, embedder={index.embedder.name}, out={out.name}",
          file=sys.stderr)
    with out.open("a") as f:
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


def split_ids(golden: str, per_cat: int = 10, full: bool = False, g5_new=G5_NEW):
    """The tune/test split over the FULL planned sample, so a partial collection keeps every
    question in the half it was assigned to (splitting only the collected rows would move them)."""
    plan = [{"id": i.id, "category": i.category} for i in planned(golden, per_cat, full, g5_new)]
    tune, test = split(plan)
    return {r["id"] for r in tune}, {r["id"] for r in test}


def report(a):
    raw = Path(a.raw) if a.raw else (FULL_RAW if a.full else RAW)
    out_path = Path(a.out) if a.out else (ROOT / "tune_results.json" if raw.resolve() == RAW.resolve()
                                         else ROOT / f"tune_results_{raw.stem}.json")
    if raw.resolve() != RAW.resolve() and out_path.resolve() == (ROOT / "tune_results.json").resolve():
        raise SystemExit("refusing: tune_results.json belongs to answers_raw.jsonl; pass a different --out")
    rows = read_rows(raw)
    tune_ids, test_ids = split_ids(a.golden, a.per_cat, a.full, a.g5_new)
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
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--golden", default=str(ROOT / "golden.jsonl"))
    c.add_argument("--llm", default=None, help="default ollama:qwen2.5:3b, or the 7b with --full")
    c.add_argument("--per-cat", type=int, default=10)
    c.add_argument("--full", action="store_true", help="all golden questions + golden_g5_new.jsonl")
    c.add_argument("--out", default=None, help="rows file to write and resume (default answers_raw_full.jsonl with --full)")
    c.add_argument("--g5-new", default=str(G5_NEW))
    r = sub.add_parser("report")
    r.add_argument("--golden", default=str(ROOT / "golden.jsonl"))
    r.add_argument("--per-cat", type=int, default=10)
    r.add_argument("--full", action="store_true", help="split over all golden questions + golden_g5_new.jsonl")
    r.add_argument("--raw", default=None, help="rows file to read (default answers_raw_full.jsonl with --full)")
    r.add_argument("--out", default=None, help="results json to write (default never tune_results.json for another rows file)")
    r.add_argument("--g5-new", default=str(G5_NEW))
    a = ap.parse_args(argv)
    collect(a) if a.cmd == "collect" else report(a)


if __name__ == "__main__":
    main()
