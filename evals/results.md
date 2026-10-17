# LabelLens eval results

Golden set: 21 questions {'G1': 3, 'G2': 3, 'G3': 1, 'G4': 2, 'G5': 12}. Embedder: `hash-embedder`, reranker: `overlap-reranker`, LLM: `stub`.

> Stand-in embedder in use (HF models unavailable); numbers are NOT representative.
> StubLLM in use (no Ollama); answer metrics test the pipeline, not a model.

## Retrieval baselines (answerable questions)

| Mode | Recall@8 | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense | 88.9 | 100.0 | 100.0 | 100.0 | 100.0 | 50.0 | 1.0 | 1.5 |
| bm25 | 88.9 | 88.9 | 100.0 | 100.0 | 100.0 | 50.0 | 0.1 | 0.2 |
| hybrid | 88.9 | 100.0 | 100.0 | 100.0 | 100.0 | 50.0 | 1.0 | 1.2 |
| hybrid_rerank | 88.9 | 94.4 | 100.0 | 100.0 | 100.0 | 50.0 | 1.1 | 1.4 |

## End-to-end (hybrid_rerank + answer)

| Metric | Value |
|---|---|
| Abstention accuracy | 61.9% |
| Abstention accuracy on G5 | 50.0% |
| Citation precision | 47.6% |
| Verifier support rate | 71.9% |
| Faithfulness (Ragas) | - |
| Answer relevancy (Ragas) | - |
| Latency p50 / p95 ms | 1.0 / 1.0 |
| Tokens / query | 330.5 |
| Cost / query | $0.0000 |
| Suggested LABELLENS_MIN_SCORE | 0.2917 (G5 split accuracy 95.2%) |

_Generated 2026-10-17 13:32:17 by `python -m evals.run`. Not medical advice._
