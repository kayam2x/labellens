# LabelLens eval results

Run 2026-10-22. Golden set: 300 questions (60 each G1-G5; G4 regenerated so every item has a substantive 8+ word change). Index rebuilt from 500 openFDA Rx labels + 114 older DailyMed versions (42,405 chunks). Embedder `BAAI/bge-small-en-v1.5`, reranker `BAAI/bge-reranker-base` (int8, top 20 candidates, 128 tokens), answers `ollama:qwen2.5:3b` on 2 CPU cores.

## Retrieval baselines (240 answerable questions)

| Mode | Recall@8 | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense | 82.6 | 76.4 | 88.3 | 96.7 | 45.6 | 100.0 | 271.2 | 359.2 |
| bm25 | 78.3 | 70.4 | 95.0 | 78.3 | 40.0 | 100.0 | 112.5 | 178.0 |
| hybrid | 81.5 | 74.9 | 90.0 | 90.0 | 46.1 | 100.0 | 274.7 | 370.1 |
| hybrid_rerank | 86.7 | 81.7 | 93.3 | 96.7 | 56.7 | 100.0 | 2105.0 | 2438.4 |

### vs previous run (2026-10-17)

| hybrid_rerank | Before | After |
|---|---|---|
| Recall@8 overall | 69.3 | **86.7** |
| G1 / G2 / G3 / G4 | 100 / 100 / 62.2 / 15.0 | 93.3 / 96.7 / 56.7 / **100** |
| MRR | 65.8 | 81.7 |
| p50 / p95 latency | 15.1 s / 19.9 s | **2.1 s / 2.4 s** |

Gains: version routing (change questions search both named versions and pin old/new pairs) fixed G4; int8 + 20-candidate + 128-token reranking cut latency ~7x. Costs: G1 -6.7, G2 -3.3, G3 -5.5 points, most likely because the reranker now sees only the first ~90 words of each chunk and only 20 candidates. `LABELLENS_RERANK_CANDIDATES=24` buys back some recall at ~3.1 s p95. BM25/dense p50 rose (16->113 ms, 70->271 ms) because the drug-boost fusion adds filtered searches.

## End-to-end answers (hybrid_rerank + qwen2.5:3b, re-collected with the new prompt/parser/gates)

Same 100-question sample (all 60 G5 + 10 each G1-G4, seed 11) and the same sha1 tune/test split as before. **The collection was cut short**: on this shared 8 GB / 2-core box each question took 1.5-4 min, the collector was OOM-killed once and hung twice on runaway generations (now capped, see notes). Collected: 39 of 100, ordered so the **test half's 20 answerable questions are complete**; 13 of 30 test-half G5 and 6 tune-half G5 were collected. No threshold tuning was possible (tune half incomplete), so the test half is scored at the **shipped defaults** (no score floor, support threshold 0.6, max drop rate 0.5).

| Metric (test half, shipped defaults) | Previous run | **This run** |
|---|---|---|
| Answer rate on answerable G1-G4 | 25.0 (5/20) [30.0 with tuned gates] | **20.0 (4/20)** |
| Refusal rate on G5 | 100 (30/30) | **100 (13/13 collected; 19/19 G5 overall)** |
| Citation precision (answered) | 66.7 | 58.3 |
| Model said NOT_FOUND on answerable | 32.5% (all 40) | **70% (14/20)** |
| Latency p50 / p95 | 81 s / 138 s | 139 s / 238 s (CPU contention) |
| Tokens / query | 3431 | 3011 |

Per category (test half, abstention correct): G1 0/5, G2 3/5, G3 1/5, G4 0/5, G5 13/13. Retry-on-bad-format fired 0 times (the model either cited properly or said NOT_FOUND).

**Reading this honestly:** the parser fix (7/40 -> 18/40 on replayed old outputs) did not show up live, because the bottleneck moved: qwen2.5:3b now answers NOT_FOUND on 14 of 20 answerable test questions, and in 12 of those 14 the gold section was in its context. A spot A/B on 4 of the refused questions with the *old* prompt gave 3 NOT_FOUND and 1 answer (a G4 storage change), so the new prompt is at most part of the cause; the new retrieval context (pinned version pairs, different top 8) and the 3B model's caution are the rest. Answer-level differences of one question = 5 points here; treat all of this as a smoke test.

LLM-judge faithfulness: **not run** this time. It needs ~200 s per answer on this CPU and only 4 answers were produced; a 4-sample number would be noise.

## Notes (read before quoting any number)

- Everything above is real models on real data; no stand-ins.
- Golden set is auto-generated and auto-validated, not hand-reviewed (`evals/review_sample.md` has a 40-item checklist for that). Template questions are easier and more lexical than real ones.
- G4 at 100% depends on the template wording ("version N ... version M" + named section). Free-form change questions fall back to the two newest versions.
- G3 (cross-drug "which labels mention X") is the weakest retrieval category; it needs a drug-class fan-out.
- Fixed during this run: `OllamaLLM` had no output cap, so a repetition loop ran for 50+ minutes (Ollama's context shift keeps it going). It now sends `num_predict` (`LABELLENS_MAX_TOKENS`, default 512) and stops after `LABELLENS_LLM_DEADLINE` seconds (default 600). `evals.tune collect` records an Ollama error as a flagged abstention instead of crashing, and `replay()` applies the new NOT_FOUND-anywhere and `section_mismatch` gates.
- Raw outputs: `evals/answers_raw.jsonl` (this run, 39 rows), `evals/answers_raw_v1.jsonl` / `evals/tune_results_v1.json` (previous run).
- Next: finish collection on a machine with more RAM (`python -m evals.tune collect` resumes), then try a 7B model; that is the lever for answer rate now, not the parser.

_Retrieval: `LABELLENS_MODELS=real python -m evals.run --no-answers`. Answers: `python -m evals.tune collect --llm ollama:qwen2.5:3b --per-cat 10 && python -m evals.tune report`. Not medical advice._
