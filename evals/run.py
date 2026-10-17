"""Eval harness (spec 4.6).  python -m evals.run [--golden evals/golden.jsonl] [--k 8]

1. Retrieval baselines: dense, bm25, hybrid, hybrid_rerank -> recall@k, MRR, p50/p95 latency.
2. End-to-end answers (hybrid_rerank + Answerer): abstention accuracy, citation precision,
   verifier support rate, latency, tokens; plus a tuned LABELLENS_MIN_SCORE suggestion from G5.
3. Ragas faithfulness / answer relevancy, only with --ragas and a working LLM.
Writes evals/results.md and evals/results.json. --gate FILE fails (exit 1) if
faithfulness (or citation precision when Ragas is off) drops >2 points vs FILE.
"""
from __future__ import annotations

import argparse
import json
import os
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


def eval_answers(items, answerer) -> tuple[dict, list[dict]]:
    rows, lat, cp, sup, abst, toks = [], [], [], [], [], []
    pos, neg = [], []
    for it in items:
        resp = answerer.ask(it.question)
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
                     "contexts": [r.get("text", "") for r in resp.get("retrieved", []) if isinstance(r, dict)],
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


def render_md(res: dict) -> str:
    k = res["k"]
    L = ["# LabelLens eval results", "",
         f"Golden set: {res['golden']['n']} questions {res['golden']['by_cat']}. "
         f"Embedder: `{res['env']['embedder']}`, reranker: `{res['env']['reranker']}`, LLM: `{res['env']['llm']}`.", ""]
    if res["env"]["warnings"]:
        L += ["> " + w for w in res["env"]["warnings"]] + [""]
    L += ["## Retrieval baselines (answerable questions)", "",
          f"| Mode | Recall@{k} | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |", "|---|---|---|---|---|---|---|---|---|"]
    for m, r in res["retrieval"].items():
        bc = r["recall_by_cat"]
        L.append(f"| {m} | {fmt(r['recall@k'], 1)} | {fmt(r['mrr'], 1)} | " +
                 " | ".join(fmt(bc.get(c), 1) for c in ("G1", "G2", "G3", "G4")) +
                 f" | {fmt(r['p50_ms'])} | {fmt(r['p95_ms'])} |")
    a = res.get("answers")
    if a:
        L += ["", "## End-to-end (hybrid_rerank + answer)", "", "| Metric | Value |", "|---|---|",
              f"| Abstention accuracy | {fmt(a['abstention_accuracy'], 1)}% |",
              f"| Abstention accuracy on G5 | {fmt(a['abstention_by_cat'].get('G5'), 1)}% |",
              f"| Citation precision | {fmt(a['citation_precision'], 1)}% |",
              f"| Verifier support rate | {fmt(a['verifier_support'], 1)}% |",
              f"| Faithfulness (Ragas) | {fmt((res.get('ragas') or {}).get('faithfulness'), 1)} |",
              f"| Answer relevancy (Ragas) | {fmt((res.get('ragas') or {}).get('answer_relevancy'), 1)} |",
              f"| Latency p50 / p95 ms | {fmt(a['p50_ms'])} / {fmt(a['p95_ms'])} |",
              f"| Tokens / query | {fmt(a['tokens_per_query'])} |",
              f"| Cost / query | ${a['cost_per_query_usd']:.4f} |",
              f"| Suggested LABELLENS_MIN_SCORE | {a['suggested_min_score'] if a['suggested_min_score'] is None else round(a['suggested_min_score'], 4)} "
              f"(G5 split accuracy {fmt(a['min_score_accuracy'], 1)}%) |"]
    L += ["", f"_Generated {res['generated_at']} by `python -m evals.run`. Not medical advice._", ""]
    return "\n".join(L)


def gate(res: dict, baseline_path: str, tol: float = 0.02) -> list[str]:
    base = json.loads(Path(baseline_path).read_text())
    fails = []
    for key, get in (("faithfulness", lambda r: (r.get("ragas") or {}).get("faithfulness")),
                     ("citation_precision", lambda r: (r.get("answers") or {}).get("citation_precision")),
                     ("recall@k", lambda r: r["retrieval"]["hybrid_rerank"]["recall@k"])):
        b, c = get(base), get(res)
        if b is not None and c is not None and c < b - tol:
            fails.append(f"{key} dropped {100 * (b - c):.1f} pts ({100 * b:.1f} -> {100 * c:.1f})")
    return fails


def run(golden: str, k: int = 8, index_dir: str | None = None, llm: str | None = None,
        answers: bool = True, ragas: bool = False) -> dict:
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
        a = Answerer(llm=client, retrieve_fn=lambda q, **kw: retrieve(q, k=kw.get("k", k), filters=kw.get("filters"), index=index))
        res["answers"], rows = eval_answers(items, a)
        res["ragas"] = eval_ragas(rows) if ragas and llm_name != "stub" else None
        res["per_question"] = rows
    res["env"] = {"embedder": emb, "reranker": rr, "llm": llm_name, "warnings": warnings}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(ROOT / "golden.jsonl"))
    ap.add_argument("--db", default=os.getenv("LABELLENS_DB", "data/labellens.db"))
    ap.add_argument("--index", default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--llm", default=None, help="stub | ollama[:model]")
    ap.add_argument("--no-answers", action="store_true")
    ap.add_argument("--ragas", action="store_true")
    ap.add_argument("--out", default=str(ROOT))
    ap.add_argument("--gate", default=None, help="baseline results.json; exit 1 on a >2pt drop")
    a = ap.parse_args(argv)
    if not Path(a.golden).exists():
        from .generate import main as gen
        gen(["--db", a.db, "--out", a.golden])
    res = run(a.golden, a.k, a.index, a.llm, not a.no_answers, a.ragas)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(render_md(res))
    (out / "results.json").write_text(json.dumps(res, indent=2, default=str))
    print(render_md(res))
    if a.gate:
        fails = gate(res, a.gate)
        if fails:
            print("EVAL GATE FAILED: " + "; ".join(fails), file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
