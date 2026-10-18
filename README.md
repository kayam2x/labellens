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

## Results (real models, 500 Rx labels + 114 past versions)

300 auto-validated golden questions (60 per category) over 500 openFDA Rx labels plus 114 older DailyMed versions of 60 of them. Embedder `BAAI/bge-small-en-v1.5`, reranker `BAAI/bge-reranker-base`, answers by `qwen2.5:3b` via Ollama on CPU. Full details in `evals/results.md`.

| Mode | Recall@8 | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense | 59.5 | 53.7 | 88.3 | 93.3 | 45.6 | 10.8 | 70.2 | 149.6 |
| bm25 | 54.3 | 47.8 | 93.3 | 75.0 | 38.9 | 10.0 | 15.9 | 25.9 |
| hybrid | 59.4 | 54.7 | 88.3 | 88.3 | 46.7 | 14.2 | 71.9 | 149.7 |
| hybrid_rerank | 69.3 | 65.8 | 100.0 | 100.0 | 62.2 | 15.0 | 15068.5 | 19875.2 |

Answer level, held-out test half (50 of 100 sampled questions; thresholds tuned on the other 50): abstention accuracy 72.0%, G5 refusal 100%, answer rate on answerable 30% (6/20), citation precision 55.6%, p50 latency 81 s on 2 CPU cores.

Honest notes:
- The golden set is template-generated and auto-validated, not hand-reviewed; G1/G2 at 100% overstates real use.
- G4 (what changed between versions) is weak because retrieval defaults to latest versions only. 5 of 60 G4 items also differ only in case/punctuation between versions.
- The 3B model often formats citations in a way the verifier drops (`[1] Sentence.` or `(1)`), so most answerable questions end up abstained. A 7B+ model or a looser citation parser is the next fix; threshold tuning moved results by one question, which is noise at this sample size.
- Reranking 50 candidates on CPU costs about 15 s per query.
