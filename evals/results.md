# LabelLens eval results

Golden set: 300 questions {'G1': 60, 'G2': 60, 'G3': 60, 'G4': 60, 'G5': 60}. Embedder: `BAAI/bge-small-en-v1.5`, reranker: `BAAI/bge-reranker-base`, LLM: `ollama:qwen2.5:7b-instruct`.

## Retrieval baselines (answerable questions)

n = 240 answerable questions per mode (G1 60, G2 60, G3 60, G4 60); latency is over the same queries. No intervals: per-question retrieval hits are not stored.

| Mode | Recall@8 | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense | 82.5 | 76.7 | 88.3 | 96.7 | 45.0 | 100.0 | 153.0 | 205.0 |
| bm25 | 78.8 | 70.6 | 95.0 | 80.0 | 40.0 | 100.0 | 107.0 | 139.6 |
| hybrid | 81.2 | 74.8 | 90.0 | 88.3 | 46.7 | 100.0 | 161.6 | 357.4 |
| hybrid_rerank | 86.2 | 80.7 | 95.0 | 95.0 | 55.0 | 100.0 | 3121.4 | 5066.6 |

## End-to-end (hybrid_rerank + answer)

> **Older run (2026-10-31).** This block predates the current pipeline and the 7B re-run. For the current end-to-end numbers see `evals/report_7b_v2.txt`. It was not regenerated.

| Metric | Value | n |
|---|---|---|
| Abstention accuracy | 53.7% | 300 questions |
| Abstention accuracy on G5 | 96.7% | 60 G5 questions |
| Citation precision | 82.1% | 103 answered answerable |
| Verifier support rate | 55.3% | n not stored |
| Faithfulness (LLM judge) | - | not run |
| Faithfulness (Ragas) | - | not run |
| Answer relevancy (Ragas) | - | not run |
| Latency p50 / p95 ms | 12953.5 / 20442.3 | 300 questions |
| Tokens / query | 2585.7 | 300 questions |
| Cost / query | $0.0000 | 300 questions |
| Suggested LABELLENS_MIN_SCORE | 0.1048 (G5 split accuracy 84.7%) | n not stored |

## Answer-level, held-out test half (n = 50 questions)

Source: `evals/audit_replay.json`, a replay of `evals/answers_raw.jsonl` (ollama:qwen2.5:7b-instruct, embedder `BAAI/bge-small-en-v1.5`), test half. This is a different run from the End-to-end block above; do not compare the two. Intervals are 95% percentile bootstrap (`evals/bootstrap.py`, 10,000 resamples, seed 20261209), scope gate on. Percentages use the same rounding as the tables above (nearest, exact ties to even).

> g2-0107 and g5-0044, both in the test half, were viewed during T3 verifier debugging (branch feat/verifier-rules); that debugging led to the generic /day unit rule. Test-half provenance is therefore not fully blind for those two questions. These replay numbers come from stored rows and were not recomputed after that debugging.

| Metric | Thresholds | Value | 95% interval | n |
|---|---|---|---|---|
| Refusal of unanswerable | chosen on the tune half (support 0.0, max drop 0.5) | 100.0% (30 of 30) | 100.0 to 100.0% | 30 unanswerable |
| Answered of answerable | chosen on the tune half (support 0.0, max drop 0.5) | 65.0% (13 of 20) | 45.0 to 85.0% | 20 answerable |
| Balanced accuracy | chosen on the tune half (support 0.0, max drop 0.5) | 82.5% | 72.5 to 92.5% | 50 questions |
| Citation precision | chosen on the tune half (support 0.0, max drop 0.5) | 87.2% | 73.1 to 100.0% | 13 answered answerable |
| Refusal of unanswerable | deployed defaults (support 0.6, max drop 0.5) | 100.0% (30 of 30) | 100.0 to 100.0% | 30 unanswerable |
| Answered of answerable | deployed defaults (support 0.6, max drop 0.5) | 40.0% (8 of 20) | 20.0 to 60.0% | 20 answerable |
| Balanced accuracy | deployed defaults (support 0.6, max drop 0.5) | 70.0% | 60.0 to 80.0% | 50 questions |
| Citation precision | deployed defaults (support 0.6, max drop 0.5) | 85.4% | 66.7 to 100.0% | 8 answered answerable |

With the scope gate off (chosen thresholds) the model refused 28 of 30 unanswerable questions. No interval: this count is not bootstrapped.

_Generated 2026-10-31 21:29:40 by `python -m evals.run`. Not medical advice._
