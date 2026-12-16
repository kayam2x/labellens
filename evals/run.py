"""Eval harness (spec 4.6).  python -m evals.run [--golden evals/golden.jsonl] [--k 8]

1. Retrieval baselines: dense, bm25, hybrid, hybrid_rerank -> recall@k, MRR, p50/p95 latency.
2. End-to-end answers (hybrid_rerank + Answerer): abstention accuracy, citation precision,
   verifier support rate, latency, tokens; plus a tuned LABELLENS_MIN_SCORE suggestion from G5.
3. Optional faithfulness: --judge [ollama:qwen2.5:3b] (local claim-level LLM judge, evals/judge.py)
   or --ragas (Ragas library; needs its own LLM config).
Writes evals/results.md (markdown tables) and evals/results.json. --gate FILE fails (exit 1) if
faithfulness, citation precision or hybrid_rerank recall drops >2 points vs FILE.

results.json schema (read by GET /metrics -> web /metrics page):
{
  "schema_version": 2,
  "k": int, "generated_at": "YYYY-MM-DD HH:MM:SS",
  "golden": {"n": int, "by_cat": {"G1": int, ...}},
  "env": {"embedder": str, "reranker": str, "llm": str, "judge": str|null, "warnings": [str]},
  "retrieval": {mode: {"recall@k", "mrr": float 0-1, "n": int, "p50_ms", "p95_ms": float,
                       "recall_by_cat": {"G1": float, ...}}},          # mode in dense|bm25|hybrid|hybrid_rerank
  "answers": {...} | absent,      # abstention_accuracy, abstention_by_cat, citation_precision,
                                  # verifier_support, p50_ms, p95_ms, tokens_per_query, cost_per_query_usd,
                                  # suggested_min_score, min_score_accuracy
  "judge": {"faithfulness": float|null, "n_answers", "n_claims", "errors": int, "judge": str} | null,
  "ragas": {"faithfulness", "answer_relevancy": float} | null,
  "rows": [EvalRow],              # flat table for the web page, one per system:
      # {"system": str, "recall_at_8"?, "mrr"?, "faithfulness"?, "answer_relevance"?,
      #  "citation_precision"?, "abstention_accuracy"?: float 0-1, "p50_ms"?, "p95_ms"?: float,
      #  "cost_per_query"?: float}. Missing keys mean "not measured". Retrieval-only systems
      # carry recall/mrr/latency; the "<mode> + <llm>" row carries the answer metrics.
  "per_question": [...]           # only when answers ran
}
All rates are fractions 0-1 in JSON; results.md shows them as percentages.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from . import metrics as M
from .schema import load_golden

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")
ROOT = Path(__file__).resolve().parent
_SRC = ROOT.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def ollama_up() -> bool:
    import urllib.request
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        urllib.request.urlopen(host + "/api/tags", timeout=1.5)
        return True
    except Exception:
        return False


def pick_llm(name: str | None):
    from labellens.answer import StubLLM
    from labellens.answer.llm import get_llm
    name = name or os.getenv("LABELLENS_LLM", "ollama")
    if name.startswith("ollama") and not ollama_up():
        print("ollama not reachable; using StubLLM (answer metrics are a pipeline smoke test only)", file=sys.stderr)
        return StubLLM()
    return get_llm(name)


def eval_retrieval(items, index, k: int, retrieve_fn=None) -> dict:
    if retrieve_fn is None:
        from labellens.retrieve import retrieve as retrieve_fn
    ans = [i for i in items if i.answerable]
    out = {}
    for mode in MODES:
        rec, rr, lat, per_cat = [], [], [], {}
        for it in ans:
            t0 = time.perf_counter()
            res = retrieve_fn(it.question, k=max(k, 10), mode=mode, index=index)
            lat.append((time.perf_counter() - t0) * 1000)
            r, m = M.recall_at_k(res, it.gold, k), M.reciprocal_rank(res[:k], it.gold)
            rec.append(r)
            rr.append(m)
            per_cat.setdefault(it.category, []).append(r)
        out[mode] = {"recall@k": M.mean(rec), "mrr": M.mean(rr), "n": len(ans),
                     "p50_ms": M.percentile(lat, 50), "p95_ms": M.percentile(lat, 95),
                     "recall_by_cat": {c: M.mean(v) for c, v in sorted(per_cat.items())}}
    return out


def eval_answers(items, answerer, last_chunks: list | None = None) -> tuple[dict, list[dict]]:
    """last_chunks: a list the retrieve_fn fills with the chunks it returned for the current
    question, so the judge can see the cited chunk text (the response only carries spans)."""
    rows, lat, cp, sup, abst, toks = [], [], [], [], [], []
    pos, neg = [], []
    for it in items:
        if last_chunks is not None:
            last_chunks.clear()
        resp = answerer.ask(it.question)
        by_id = {getattr(c, "chunk_id", None): getattr(c, "text", "") for c in (last_chunks or [])}
        cited_ctx = [by_id.get(c.get("chunk_id")) or c.get("span", "") for c in resp.get("citations") or []]
        top = max((r.get("score", 0) for r in resp.get("retrieved", []) if isinstance(r, dict)), default=None)
        if top is not None:
            (pos if it.answerable else neg).append(top)
        ok = M.abstention_correct(resp["abstained"], it.answerable)
        abst.append(ok)
        lat.append(resp.get("latency_ms") or 0)
        t = resp.get("tokens") or {}
        toks.append((t.get("prompt") or 0) + (t.get("completion") or 0))
        p = M.citation_precision(resp.get("citations"), it.gold) if it.answerable and not resp["abstained"] else None
        cp.append(p)
        v = resp.get("verification") or []
        if v:
            sup.append(sum(bool(x.get("supported")) for x in v) / len(v))
        rows.append({"id": it.id, "category": it.category, "question": it.question, "answer": resp.get("answer"),
                     "contexts": [getattr(c, "text", "") for c in (last_chunks or [])],
                     "cited_contexts": cited_ctx, "citations": resp.get("citations") or [],
                     "abstained": resp["abstained"], "abstain_ok": ok, "citation_precision": p, "top_score": top})
    thr, thr_acc = M.best_threshold(pos, neg)
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["abstain_ok"])
    return {"n": len(items), "abstention_accuracy": M.mean([float(x) for x in abst]),
            "abstention_by_cat": {c: M.mean([float(x) for x in v]) for c, v in sorted(by_cat.items())},
            "citation_precision": M.mean(cp), "verifier_support": M.mean(sup),
            "p50_ms": M.percentile(lat, 50), "p95_ms": M.percentile(lat, 95),
            "tokens_per_query": M.mean(toks), "cost_per_query_usd": 0.0,
            "suggested_min_score": thr, "min_score_accuracy": thr_acc}, rows


def eval_ragas(rows) -> dict | None:
    """Optional. Needs `pip install ragas` and an LLM it can reach (e.g. OPENAI_API_KEY or a
    langchain-ollama wrapper configured via env). Returns None if unavailable."""
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.metrics import answer_relevancy, faithfulness
    except Exception as e:  # noqa: BLE001
        print(f"ragas unavailable: {e}", file=sys.stderr)
        return None
    data = [{"user_input": r["question"], "response": r["answer"], "retrieved_contexts": r["contexts"]}
            for r in rows if not r["abstained"] and r["answer"]]
    if not data:
        return None
    try:
        res = evaluate(EvaluationDataset.from_list(data), metrics=[faithfulness, answer_relevancy])
        df = res.to_pandas()
        return {"faithfulness": float(df["faithfulness"].mean()), "answer_relevancy": float(df["answer_relevancy"].mean())}
    except Exception as e:  # noqa: BLE001
        print(f"ragas failed: {e}", file=sys.stderr)
        return None


def fmt(x, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.1f}" if pct else f"{x:.1f}"


def build_rows(res: dict) -> list[dict]:
    """Flat per-system rows for the web /metrics table (schema in the module docstring)."""
    k = res["k"]
    rows = []
    for m, r in res["retrieval"].items():
        rows.append({"system": m, f"recall_at_{k}": r["recall@k"], "mrr": r["mrr"],
                     "p50_ms": r["p50_ms"], "p95_ms": r["p95_ms"]})
    a = res.get("answers")
    if a:
        j, rg = res.get("judge") or {}, res.get("ragas") or {}
        hr = res["retrieval"].get("hybrid_rerank", {})
        row = {"system": f"hybrid_rerank + {res['env']['llm']}", f"recall_at_{k}": hr.get("recall@k"),
               "mrr": hr.get("mrr"), "faithfulness": j.get("faithfulness", rg.get("faithfulness")),
               "answer_relevance": rg.get("answer_relevancy"), "citation_precision": a["citation_precision"],
               "abstention_accuracy": a["abstention_accuracy"], "p50_ms": a["p50_ms"], "p95_ms": a["p95_ms"],
               "cost_per_query": a["cost_per_query_usd"]}
        rows.append(row)
    return [{key: v for key, v in r.items() if v is not None} for r in rows]


# The hand-written label above the End-to-end block of an older run (issue #6). It belongs to one run,
# so it is carried over only while results.json still holds that run (same date), never onto a fresh one.
OLDER_RUN_RE = re.compile(r"^> \*\*Older run \((\d{4}-\d{2}-\d{2})\)\.\*\*.*$", re.M)
AUDIT_FILE = "audit_replay.json"


def older_run_note(prior_md: str | None, generated_at: str) -> str | None:
    """The prior results.md's 'Older run (DATE)' line, if DATE is the date of this results.json."""
    m = OLDER_RUN_RE.search(prior_md or "")
    return m.group(0) if m and m.group(1) == generated_at[:10] else None


def _interval_row(label: str, thr: str, ci: dict, count: tuple[int, int] | None, n_note: str) -> str:
    val = f"{fmt(ci['point'], 1)}%" + (f" ({count[0]} of {count[1]})" if count else "")
    return (f"| {label} | {thr} | {val} | {fmt(ci['lo'], 1)} to {fmt(ci['hi'], 1)}% | {n_note} |")


def render_audit_section(audit: dict) -> list[str]:
    """Held-out answer-level numbers and their bootstrap intervals, copied from evals/audit_replay.json
    (written by evals/audit_replay.py with evals/bootstrap.py). Nothing is computed here."""
    ch, df = audit["thresholds_chosen"], audit["thresholds_defaults"]
    L = ["", f"## Answer-level, held-out test half (n = {audit['n_questions']} questions)", "",
         f"Source: `evals/{AUDIT_FILE}`, a replay of `{audit['source']}` ({audit['llm']}, embedder `{audit['embedder']}`), "
         f"{audit['split']}. This is a different run from the End-to-end block above; do not compare the two. "
         f"Intervals are 95% percentile bootstrap (`evals/bootstrap.py`, {audit['bootstrap_chosen_gate_on']['n_resamples']:,} "
         f"resamples, seed {audit['bootstrap_chosen_gate_on']['seed']}), scope gate on. Percentages use the same rounding as the tables above (nearest, exact ties to even).",
         "", f"> {audit['provenance_note']}", "",
         "| Metric | Thresholds | Value | 95% interval | n |", "|---|---|---|---|---|"]
    for name, thr, key in (("chosen on the tune half", ch, "chosen"), ("deployed defaults", df, "defaults")):
        tag = f"{name} (support {thr['support']}, max drop {thr['max_drop_rate']})"
        b, g = audit[f"bootstrap_{key}_gate_on"], audit[f"{key}_gate_on"]
        ref, ans = g["refusals_of_unanswerable"], g["answered_of_answerable"]
        L += [_interval_row("Refusal of unanswerable", tag, b["refusal_rate_unanswerable"], (ref["count"], ref["n"]),
                            f"{ref['n']} unanswerable"),
              _interval_row("Answered of answerable", tag, b["answer_rate_answerable"], (ans["count"], ans["n"]),
                            f"{ans['n']} answerable"),
              _interval_row("Balanced accuracy", tag, b["balanced_accuracy"], None, f"{b['balanced_accuracy']['n']} questions"),
              _interval_row("Citation precision", tag, b["citation_precision"], None,
                            f"{b['citation_precision']['n']} answered answerable")]
    off = audit["chosen_gate_off"]["refusals_of_unanswerable"]
    L += ["", f"With the scope gate off (chosen thresholds) the model refused {off['count']} of {off['n']} unanswerable "
              f"questions. No interval: this count is not bootstrapped."]
    return L


def render_md(res: dict, prior_md: str | None = None, audit: dict | None = None) -> str:
    """prior_md: the existing results.md, so the 'Older run' label survives a regeneration of the same run.
    audit: parsed evals/audit_replay.json, rendered as its own section with its bootstrap intervals."""
    k = res["k"]
    by_cat = res["golden"]["by_cat"]
    L = ["# LabelLens eval results", "",
         f"Golden set: {res['golden']['n']} questions {by_cat}. "
         f"Embedder: `{res['env']['embedder']}`, reranker: `{res['env']['reranker']}`, LLM: `{res['env']['llm']}`.", ""]
    if res["env"]["warnings"]:
        L += ["> " + w for w in res["env"]["warnings"]] + [""]
    n_ret = {r["n"] for r in res["retrieval"].values()}
    cats = [c for c in next(iter(res["retrieval"].values()))["recall_by_cat"]] if res["retrieval"] else []
    L += ["## Retrieval baselines (answerable questions)", "",
          f"n = {', '.join(str(n) for n in sorted(n_ret))} answerable questions per mode ("
          + ", ".join(f"{c} {by_cat.get(c, '?')}" for c in cats) + "); latency is over the same queries. "
          "No intervals: per-question retrieval hits are not stored.", "",
          f"| Mode | Recall@{k} | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |", "|---|---|---|---|---|---|---|---|---|"]
    for m, r in res["retrieval"].items():
        bc = r["recall_by_cat"]
        L.append(f"| {m} | {fmt(r['recall@k'], 1)} | {fmt(r['mrr'], 1)} | " +
                 " | ".join(fmt(bc.get(c), 1) for c in ("G1", "G2", "G3", "G4")) +
                 f" | {fmt(r['p50_ms'])} | {fmt(r['p95_ms'])} |")
    a = res.get("answers")
    if a:
        L += ["", "## End-to-end (hybrid_rerank + answer)", ""]
        note = older_run_note(prior_md, res["generated_at"])
        if note:
            L += [note, ""]
        nq = a.get("n", res["golden"]["n"])
        n_cp = sum(q.get("citation_precision") is not None for q in res.get("per_question") or [])
        n_cp_txt = f"{n_cp} answered answerable" if n_cp else "n not stored"
        n_g5 = by_cat.get("G5")
        n_txt = f"{nq} questions"
        L += ["| Metric | Value | n |", "|---|---|---|",
              f"| Abstention accuracy | {fmt(a['abstention_accuracy'], 1)}% | {n_txt} |",
              f"| Abstention accuracy on G5 | {fmt(a['abstention_by_cat'].get('G5'), 1)}% | {n_g5} G5 questions |",
              f"| Citation precision | {fmt(a['citation_precision'], 1)}% | {n_cp_txt} |",
              f"| Verifier support rate | {fmt(a['verifier_support'], 1)}% | n not stored |",
              f"| Faithfulness (LLM judge{', ' + res['judge']['judge'] if res.get('judge') else ''}) | "
              f"{fmt((res.get('judge') or {}).get('faithfulness'), 1)}"
              f"{'% (' + str(res['judge']['n_answers']) + ' answers, ' + str(res['judge']['n_claims']) + ' claims)' if (res.get('judge') or {}).get('faithfulness') is not None else ''} | "
              f"{'see value' if (res.get('judge') or {}).get('faithfulness') is not None else 'not run'} |",
              f"| Faithfulness (Ragas) | {fmt((res.get('ragas') or {}).get('faithfulness'), 1)} | "
              f"{'not run' if not (res.get('ragas') or {}).get('faithfulness') else n_txt} |",
              f"| Answer relevancy (Ragas) | {fmt((res.get('ragas') or {}).get('answer_relevancy'), 1)} | "
              f"{'not run' if not (res.get('ragas') or {}).get('answer_relevancy') else n_txt} |",
              f"| Latency p50 / p95 ms | {fmt(a['p50_ms'])} / {fmt(a['p95_ms'])} | {n_txt} |",
              f"| Tokens / query | {fmt(a['tokens_per_query'])} | {n_txt} |",
              f"| Cost / query | ${a['cost_per_query_usd']:.4f} | {n_txt} |",
              f"| Suggested LABELLENS_MIN_SCORE | {a['suggested_min_score'] if a['suggested_min_score'] is None else round(a['suggested_min_score'], 4)} "
              f"(G5 split accuracy {fmt(a['min_score_accuracy'], 1)}%) | n not stored |"]
    if audit:
        L += render_audit_section(audit)
    L += ["", f"_Generated {res['generated_at']} by `python -m evals.run`. Not medical advice._", ""]
    return "\n".join(L)


def gate(res: dict, baseline_path: str, tol: float = 0.02) -> list[str]:
    base = json.loads(Path(baseline_path).read_text())
    fails = []
    def faith(r):
        return (r.get("judge") or {}).get("faithfulness") or (r.get("ragas") or {}).get("faithfulness")
    for key, get in (("faithfulness", faith),
                     ("citation_precision", lambda r: (r.get("answers") or {}).get("citation_precision")),
                     ("recall@k", lambda r: r["retrieval"]["hybrid_rerank"]["recall@k"])):
        b, c = get(base), get(res)
        if b is not None and c is not None and c < b - tol:
            fails.append(f"{key} dropped {100 * (b - c):.1f} pts ({100 * b:.1f} -> {100 * c:.1f})")
    return fails


def run(golden: str, k: int = 8, index_dir: str | None = None, llm: str | None = None,
        answers: bool = True, ragas: bool = False, judge: str | None = None, judge_chat=None) -> dict:
    """judge: "ollama[:model]" to run the claim-level LLM judge; judge_chat overrides the client (tests)."""
    from labellens.retrieve import retrieve
    from labellens.retrieve.core import get_index
    items = load_golden(golden)
    index = get_index(index_dir) if index_dir else get_index()
    warnings = []
    emb = getattr(getattr(index, "embedder", None), "name", "?")
    try:
        from labellens.index.models import get_reranker
        rr = getattr(get_reranker(), "name", type(get_reranker()).__name__)
    except Exception:  # noqa: BLE001
        rr = "?"
    if "hash" in str(emb).lower() or "fake" in str(emb).lower():
        warnings.append("Stand-in embedder in use (HF models unavailable); numbers are NOT representative.")
    res = {"k": k, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "golden": {"n": len(items), "by_cat": {c: sum(i.category == c for i in items) for c in ("G1", "G2", "G3", "G4", "G5")}},
           "retrieval": eval_retrieval(items, index, k, retrieve)}
    llm_name = "-"
    if answers:
        from labellens.answer import Answerer
        client = pick_llm(llm)
        llm_name = getattr(client, "name", type(client).__name__)
        if llm_name == "stub":
            warnings.append("StubLLM in use (no Ollama); answer metrics test the pipeline, not a model.")
        last: list = []

        def rfn(q, **kw):
            out = retrieve(q, k=kw.get("k", k), filters=kw.get("filters"), index=index)
            last[:] = list(out)
            return out
        a = Answerer(llm=client, retrieve_fn=rfn)
        res["answers"], rows = eval_answers(items, a, last)
        res["judge"] = None
        if judge or judge_chat:
            from . import judge as J
            chat = judge_chat
            if chat is None:
                if not ollama_up():
                    warnings.append("--judge requested but Ollama is not reachable; faithfulness not measured.")
                else:
                    model = judge.split(":", 1)[1] if ":" in judge else J.DEFAULT_MODEL
                    chat = J.ollama_chat(model)
            if chat is not None:
                res["judge"] = J.eval_judge(rows, chat)
        res["ragas"] = eval_ragas(rows) if ragas and llm_name != "stub" else None
        res["per_question"] = rows
    res["env"] = {"embedder": emb, "reranker": rr, "llm": llm_name,
                  "judge": (res.get("judge") or {}).get("judge"), "warnings": warnings}
    res["schema_version"] = 2
    res["rows"] = build_rows(res)
    return res


def _read(p: Path) -> str | None:
    return p.read_text() if p.exists() else None


def _audit(out: Path) -> dict | None:
    p = out / AUDIT_FILE
    return json.loads(p.read_text()) if p.exists() else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(ROOT / "golden.jsonl"))
    ap.add_argument("--db", default=os.getenv("LABELLENS_DB", "data/labellens.db"))
    ap.add_argument("--index", default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--llm", default=None, help="stub | ollama[:model]")
    ap.add_argument("--no-answers", action="store_true")
    ap.add_argument("--ragas", action="store_true")
    ap.add_argument("--judge", nargs="?", const="ollama:" + "qwen2.5:3b", default=None,
                    help="claim-level LLM-judge faithfulness via Ollama (default ollama:qwen2.5:3b)")
    ap.add_argument("--out", default=str(ROOT))
    ap.add_argument("--gate", default=None, help="baseline results.json; exit 1 on a >2pt drop")
    ap.add_argument("--render-only", action="store_true",
                    help="no eval, no models: rebuild <out>/results.md from <out>/results.json (keeps the 'Older run' label)")
    ap.add_argument("--refresh", action="store_true",
                    help="no eval: add schema_version/rows to an existing <out>/results.json (results.md untouched)")
    a = ap.parse_args(argv)
    if a.refresh:
        jp = Path(a.out) / "results.json"
        res = json.loads(jp.read_text())
        res.setdefault("env", {}).setdefault("llm", "-")
        res["schema_version"], res["rows"] = 2, build_rows(res)
        jp.write_text(json.dumps(res, indent=2, default=str))
        print(f"refreshed {jp}: {len(res['rows'])} rows")
        return
    if a.render_only:
        out = Path(a.out)
        res = json.loads((out / "results.json").read_text())
        (out / "results.md").write_text(render_md(res, _read(out / "results.md"), _audit(out)))
        print(f"rewrote {out / 'results.md'} from results.json")
        return
    if not Path(a.golden).exists():
        from .generate import main as gen
        gen(["--db", a.db, "--out", a.golden])
    res = run(a.golden, a.k, a.index, a.llm, not a.no_answers, a.ragas, a.judge)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = render_md(res, _read(out / "results.md"), _audit(out))
    (out / "results.md").write_text(md)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=str))
    print(md)
    if a.gate:
        fails = gate(res, a.gate)
        if fails:
            print("EVAL GATE FAILED: " + "; ".join(fails), file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
