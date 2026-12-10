# LabelLens eval results

Golden set: 300 questions {'G1': 60, 'G2': 60, 'G3': 60, 'G4': 60, 'G5': 60}. Embedder: `BAAI/bge-small-en-v1.5`, reranker: `BAAI/bge-reranker-base`, LLM: `ollama:qwen2.5:7b-instruct`.

## Retrieval baselines (answerable questions)

| Mode | Recall@8 | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense | 82.5 | 76.7 | 88.3 | 96.7 | 45.0 | 100.0 | 153.0 | 205.0 |
| bm25 | 78.8 | 70.6 | 95.0 | 80.0 | 40.0 | 100.0 | 107.0 | 139.6 |
| hybrid | 81.2 | 74.8 | 90.0 | 88.3 | 46.7 | 100.0 | 161.6 | 357.4 |
| hybrid_rerank | 86.2 | 80.7 | 95.0 | 95.0 | 55.0 | 100.0 | 3121.4 | 5066.6 |

## End-to-end (hybrid_rerank + answer)

> **Older run (2026-10-31).** This block predates the current pipeline and the 7B re-run. For the current end-to-end numbers see `evals/report_7b_v2.txt`. It was not regenerated.

| Metric | Value |
|---|---|
| Abstention accuracy | 53.7% |
| Abstention accuracy on G5 | 96.7% |
| Citation precision | 82.1% |
| Verifier support rate | 55.3% |
| Faithfulness (LLM judge) | - |
| Faithfulness (Ragas) | - |
| Answer relevancy (Ragas) | - |
| Latency p50 / p95 ms | 12953.5 / 20442.3 |
| Tokens / query | 2585.7 |
| Cost / query | $0.0000 |
| Suggested LABELLENS_MIN_SCORE | 0.1048 (G5 split accuracy 84.7%) |

_Generated 2026-10-31 21:29:40 by `python -m evals.run`. Not medical advice._
