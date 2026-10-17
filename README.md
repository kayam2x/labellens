# LabelLens

Question answering over FDA prescription drug labels. Every answer cites the exact label section, and the system declines to answer when the labels don't support one.

> **Not medical advice.** LabelLens is a portfolio and research project. Answers can be wrong or out of date. Always check the official label and talk to a clinician or pharmacist.

## Architecture

```mermaid
flowchart LR
  A[openFDA / bulk / file] --> B[ingest: parse + LOINC map]
  B --> C[(SQLite labels.db)]
  C --> D[chunking]
  D --> E[BM25 bm25s]
  D --> F[Qdrant dense bge-small]
  Q[question] --> P[parse_query]
  P --> E & F
  E & F --> R[RRF fusion]
  R --> K[bge-reranker]
  K --> L[LLM Ollama / stub]
  L --> V[citation verifier]
  V --> API[FastAPI /ask SSE, /label, /diff, /metrics]
  API --> W[Next.js web UI]
  C --> EV[evals: golden set + baselines]
```

## Quickstart

```bash
make install   # Python deps + web deps
make ingest    # python -m labellens.ingest --subset 500
make index     # build the BM25 and dense indexes
make api       # FastAPI on :8000
make web       # Next.js on :3000 (NEXT_PUBLIC_LABELLENS_API=live)
make golden    # draft the golden question set
make eval      # writes evals/results.md and evals/results.json
make test
```

Offline mode: `LABELLENS_MODELS=fake LABELLENS_LLM=stub`. Use Ollama with `LABELLENS_LLM=ollama:<model>`.

## Results (500 real Rx labels, stand-in models)

240 auto-validated golden questions over 500 real openFDA Rx labels. BM25 is real; dense and rerank use hashing stand-ins because the HF weight CDN was blocked in the build sandbox, and G4 is empty because DailyMed (version history) was blocked. See `evals/results.md` for details and answer-level metrics.

| Mode | Recall@8 | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense | 38.5 | 26.5 | 51.7 | 45.0 | 18.9 | - | 91.8 | 108.4 |
| bm25 | 68.1 | 59.4 | 91.7 | 73.3 | 39.4 | - | 22.0 | 29.3 |
| hybrid | 56.1 | 46.5 | 75.0 | 61.7 | 31.7 | - | 95.1 | 122.6 |
| hybrid_rerank | 58.5 | 42.1 | 70.0 | 68.3 | 37.2 | - | 96.5 | 115.4 |

Rerun `LABELLENS_MODELS=real make index eval` with open internet to get real dense/rerank numbers.
