# LabelLens eval results

Golden set: 240 questions {'G1': 60, 'G2': 60, 'G3': 60, 'G4': 0, 'G5': 60}. Embedder: `hash-embedder`, reranker: `overlap-reranker`, LLM: `stub`.

> Stand-in embedder in use (HF models unavailable); numbers are NOT representative.
> StubLLM in use (no Ollama); answer metrics test the pipeline, not a model.

## Blockers in this run (2026-10-17)

- **Real models not used.** huggingface.co is reachable, but the weight CDNs it redirects to (`us.aws.cdn.hf.co`, `cas-bridge.xethub.hf.co`) are blocked by the sandbox proxy, so `bge-small-en-v1.5` and `bge-reranker-base` could not download. Dense and rerank rows use the hashing stand-ins. BM25 is unaffected and is the only fully real baseline here.
- **No G4 questions.** dailymed.nlm.nih.gov is blocked, and openFDA only serves the latest version of each label, so there is no version history to diff.
- **No Ollama.** ollama.com and registry.ollama.ai are blocked. Answer metrics use StubLLM, so they test the pipeline, not a model.
- Golden set: generated from the 500 real labels at 3x the target, then auto-validated (gold section exists and contains the hint/term, drug name maps to exactly one label, G5 fake drugs absent and "no boxed warning" claims true). 165 items dropped, all for ambiguous drug names. Not hand-reviewed yet.

To finish on a machine with open internet: `make index` with `LABELLENS_MODELS=real`, then `make eval`.

## Retrieval baselines (answerable questions)

| Mode | Recall@8 | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense | 38.5 | 26.5 | 51.7 | 45.0 | 18.9 | - | 91.8 | 108.4 |
| bm25 | 68.1 | 59.4 | 91.7 | 73.3 | 39.4 | - | 22.0 | 29.3 |
| hybrid | 56.1 | 46.5 | 75.0 | 61.7 | 31.7 | - | 95.1 | 122.6 |
| hybrid_rerank | 58.5 | 42.1 | 70.0 | 68.3 | 37.2 | - | 96.5 | 115.4 |

## End-to-end (hybrid_rerank + answer)

| Metric | Value |
|---|---|
| Abstention accuracy | 72.9% |
| Abstention accuracy on G5 | 1.7% |
| Citation precision | 23.8% |
| Verifier support rate | 92.5% |
| Faithfulness (Ragas) | - |
| Answer relevancy (Ragas) | - |
| Latency p50 / p95 ms | 102.0 / 129.1 |
| Tokens / query | 2252.3 |
| Cost / query | $0.0000 |
| Suggested LABELLENS_MIN_SCORE | 0.375 (G5 split accuracy 75.0%) |

_Generated 2026-10-17 13:46:48 by `python -m evals.run`. Not medical advice._
