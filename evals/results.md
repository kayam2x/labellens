# LabelLens eval results

Golden set: 300 questions {'G1': 60, 'G2': 60, 'G3': 60, 'G4': 60, 'G5': 60}. Embedder: `BAAI/bge-small-en-v1.5`, reranker: `BAAI/bge-reranker-base`, LLM for answers: `ollama:qwen2.5:3b` (section below).

## Retrieval baselines (answerable questions)

| Mode | Recall@8 | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense | 59.5 | 53.7 | 88.3 | 93.3 | 45.6 | 10.8 | 70.2 | 149.6 |
| bm25 | 54.3 | 47.8 | 93.3 | 75.0 | 38.9 | 10.0 | 15.9 | 25.9 |
| hybrid | 59.4 | 54.7 | 88.3 | 88.3 | 46.7 | 14.2 | 71.9 | 149.7 |
| hybrid_rerank | 69.3 | 65.8 | 100.0 | 100.0 | 62.2 | 15.0 | 15068.5 | 19875.2 |

## End-to-end answers (hybrid_rerank + qwen2.5:3b via Ollama, CPU)

Sample: 100 questions = all 60 G5 + 10 each from G1-G4 (seed 11). Split 50/50 stratified by category (sha1 of id): 50 tune / 50 test. The LLM ran once per question with every gate off; gates were then replayed offline exactly as `Answerer.stream` applies them (`python -m evals.tune report`). Thresholds were chosen on the tune half only.

Chosen on tune half: `LABELLENS_MIN_SCORE` = None (unset), `LABELLENS_SUPPORT_THRESHOLD` = 0.0, `max_drop_rate` = 0.75.

| Metric | Tune half (chosen) | **Test half (chosen)** | Test half (shipped defaults: no floor, 0.6, 0.5) |
|---|---|---|---|
| Abstention accuracy (all) | 68.0 | **72.0** | 70.0 |
| Balanced accuracy (answer rate, refusal rate) | 60.0 | **65.0** | 62.5 |
| Answer rate on answerable G1-G4 | 20.0 | **30.0** | 25.0 |
| Refusal rate on G5 | 100.0 | **100.0** | 100.0 |
| Citation precision (answered only) | 54.2 | **55.6** | 66.7 |
| Answered / answerable | 4/20 | **6/20** | 5/20 |

Per category on the test half (abstention correct): G1 20.0, G2 40.0, G3 40.0, G4 20.0, G5 100.0.

Latency p50 / p95: 81 s / 138 s per question (2 CPU cores; about 17 s of that is the reranker). Tokens/query: 3431. Cost: $0 (local). Model said NOT_FOUND on 32.5% of answerable and 88.3% of G5 questions.

## Notes (read before quoting any number)

- **What is real:** 500 openFDA Rx labels plus 114 older DailyMed SPL versions of 60 of them (42,405 chunks); `BAAI/bge-small-en-v1.5` embeddings; `BAAI/bge-reranker-base` reranking; `qwen2.5:3b` (Q4_K_M GGUF) through Ollama for answers. No stand-ins anywhere in these tables.
- **Golden set is auto-generated and auto-validated, not hand-reviewed.** 300 items, 60 per category. Template questions are easier and more lexical than real user questions, so G1/G2 at 100% recall@8 overstates real-world performance.
- **G4 retrieval is weak (15% recall@8).** Gold needs both versions of the section; the default filter returns latest versions only, so the older version is usually not retrievable without a version/as-of filter. That is a retrieval-design gap, not a metric bug.
- **Some G4 questions have near-empty diffs.** 5 of 60 G4 items (g4-0006, g4-0013, g4-0025, g4-0029, g4-0038) differ between versions only in case, spacing or punctuation, and in spot checks the `answer_hint` is often unchanged text present in both versions. G4 retrieval recall is unaffected (gold is the section in both versions), but these items are weak tests of "what changed". The generator should require a substantive diff.
- **Answer metrics are dominated by the small model's citation formatting.** qwen2.5:3b often puts citations before the sentence (`[1][2] The label...`), uses `(1)`, or answers NOT_FOUND. The verifier's sentence splitter breaks after `]`, so a leading `[1][2]` is split off from the sentence it belongs to, and `(1)` is not parsed at all; those sentences count as uncited and get dropped, so most answerable questions end up abstained. That is why G5 refusal is 100% but the answer rate is 20-30%. A 7B+ model or a lenient citation parser should move this most; thresholds barely matter at this point.
- **Tuning gain is within noise.** On 50 test questions (20 answerable), chosen settings answer 6/20 vs 5/20 with defaults; one question is 5 points. The retrieval floor stayed unset because no reranker-score cut beat "no floor" on the tune half: the model's own NOT_FOUND plus the verifier already refuse every G5.
- Small samples: answer metrics come from 100 questions, 50 per half. Treat them as a smoke-tested baseline, not a benchmark.
- Ragas faithfulness was not run (no judge LLM available offline).
- Infra fix made for this run: filtered dense search in local-mode Qdrant scanned ids in Python (minutes per query at 42k points); `Index.dense_search` now does exact numpy cosine over cached vectors when a mask is set.

_Retrieval: `LABELLENS_MODELS=real python -m evals.run --no-answers`. Answers: `python -m evals.tune collect --llm ollama:qwen2.5:3b --per-cat 10 && python -m evals.tune report`. Not medical advice._
