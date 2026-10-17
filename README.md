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

## Results (placeholder)

These numbers come from 3 synthetic fixture labels with stand-in models, so they only show that the pipeline runs. They are not real benchmark numbers.

| Mode | Recall@8 | MRR |
|---|---|---|
| dense | 88.9 | 100.0 |
| bm25 | 88.9 | 88.9 |
| hybrid | 88.9 | 100.0 |
| hybrid + rerank | 88.9 | 94.4 |

Rerun `make ingest index golden eval` with real data and models to replace this table.
