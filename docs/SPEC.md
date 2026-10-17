# LabelLens — Implementation Spec (v1)

A cited Q&A copilot over FDA drug labels. Every claim links to the exact label section and version; low-confidence questions are refused.

Not medical advice. Research and education only.

## 1. Goals

| # | Capability | Example question |
|---|---|---|
| G1 | Warnings & interactions | "Does warfarin's label list an interaction with fluconazole?" |
| G2 | Dosing & tables | "Max daily dose of metformin when eGFR is 30–45?" |
| G3 | Cross-drug comparison | "Which statins mention myopathy in Warnings and Precautions?" |
| G4 | Label changes over time | "What changed in the Boxed Warning for drug X since 2023?" |
| G5 (standout) | Calibrated abstention | Refuses with "not found in labels" instead of guessing |
| G6 (standout) | Answer audit trail | Every answer shows the retrieved chunks, scores, and the model's cited spans |

Non-goals for v1: images, user accounts, permission-aware retrieval, clinical decision support.

## 2. Data

- **Source:** openFDA `/drug/label` bulk download (JSON, ~13 zip parts), plus the DailyMed SPL history API for version history on a subset.
- **Scope:** all human Rx labels (~10–15k documents). A dev subset of 500 labels for fast iteration.
- **Version key:** `set_id` (stable across versions) + `version` + `effective_time`. Each version is stored, never overwritten. A content hash prevents re-indexing unchanged labels.
- **Disk budget:** raw data stays under ~3 GB. Raw zips are deleted after parsing. Everything lives in the cloud workspace; nothing goes on the Mac.

## 3. Architecture

```
openFDA / DailyMed
      │
  ingest/        fetch → parse sections → extract tables → hash → versions table (SQLite)
      │
  index/         section-aware chunks → BM25 (tantivy or bm25s) + dense (bge-small, Qdrant local)
      │
  retrieve/      query parse (drug names via RxNorm-lite dictionary, section intent)
                 → metadata filter → hybrid search (RRF fusion) → cross-encoder rerank
      │
  answer/        LLM (Ollama, e.g. qwen2.5 7B; swappable to API) with forced [n] citations
                 → citation verifier (each sentence must be supported by a cited chunk)
                 → abstain if retrieval score or support check fails
      │
  api/           FastAPI: /ask (streaming SSE), /label/{set_id}, /diff/{set_id}, /metrics
      │
  web/           Next.js + Tailwind: chat, citation chips, source side panel, diff viewer
      │
  evals/         golden set (300 Qs) + Ragas + custom metrics → results table + CI gate
```

## 4. Components and contracts

### 4.1 ingest
- `labellens ingest --subset 500 | --full`
- Output tables: `labels(set_id, version, effective_time, brand, generic, rx_otc, hash)`, `sections(id, set_id, version, loinc_code, title, text)`, `tables(id, section_id, html, rows_json)`.
- Section names come from the SPL LOINC codes, not free-text headings.

### 4.2 index
- Chunking: one chunk per subsection, split to ≤512 tokens with 64-token overlap. Each chunk carries `set_id, version, section, drug names`.
- Tables become chunks of their own: a markdown version for embedding and the raw rows for exact answers.
- Dense: `BAAI/bge-small-en-v1.5` (runs on CPU). Sparse: BM25.

### 4.3 retrieve
- Hybrid with Reciprocal Rank Fusion, top 50 → reranker (`BAAI/bge-reranker-base`) → top 8.
- Filters: drug, section, and version/date when the question asks for it.
- G3 comparisons: fan out one retrieval per drug, then merge.
- G4 diffs: section-level text diff between two versions, then summarized with citations to both versions.

### 4.4 answer
- The prompt requires `[n]` after every factual sentence.
- Verifier: an NLI/LLM check that each cited chunk supports its sentence. Unsupported sentences are dropped, and if too many drop, the system abstains.
- Response JSON: `{answer, citations:[{n, set_id, version, section, span}], abstained, latency_ms, tokens}`.

### 4.5 api + web
- FastAPI streams the answer over SSE, then the citations.
- Next.js UI: chat on the left, the source label section on the right with the cited span highlighted, a version diff view, and a `/metrics` eval dashboard page.
- UI quality follows the rules from `ui-ux-pro-max-skill`, `impeccable`, and `taste-skill` (cloned from GitHub before any UI work starts).

### 4.6 evals
- Golden set: 300 questions (60 per G1–G4, 60 unanswerable for G5). Generated from the labels, then spot-checked by hand.
- Metrics: recall@k and MRR (retrieval); faithfulness and answer relevance (Ragas); citation precision; abstention accuracy; p50/p95 latency; cost per query.
- Baselines: dense-only, BM25-only, hybrid, and hybrid + rerank. That table is the LinkedIn headline.
- `make eval` writes `evals/results.md`. CI fails if faithfulness drops more than 2 points.

## 5. Stack

Python 3.11, uv, SQLite, Qdrant (local mode), bm25s, sentence-transformers, Ollama, FastAPI, Next.js 15 + Tailwind, Ragas, pytest, GitHub Actions. Total cost ≈ $0.

## 6. Repo layout

```
labellens/
  src/labellens/{ingest,index,retrieve,answer,api}/
  web/
  evals/{golden.jsonl,run.py,results.md}
  tests/
  docs/{SPEC.md,ARCHITECTURE.md}
  Makefile  pyproject.toml  README.md
```

## 7. Build plan (sub-agents)

Phase A runs in parallel. Each builder owns one folder and codes against the contracts in section 4:

1. **Ingest agent:** `ingest/` + tests on the 500-label subset
2. **Retrieval agent:** `index/` + `retrieve/` + tests
3. **Answer/API agent:** `answer/` + `api/` + tests
4. **Web agent:** `web/` (mocks the API until it exists)
5. **Eval agent:** golden set + harness

Phase B is cross-review. Each reviewer checks another agent's folder against this spec, runs the tests, and files fixes. Reviewers can't approve their own folder.

Phase C is integration. End-to-end run on the subset, then the first eval table.

## 8. Definition of done (v1)
- `make demo` runs the whole thing locally on the 500-label subset
- The eval table shows hybrid + rerank beating the baselines
- Every answer in the demo has working citation links
- The README has an architecture diagram, results, and the disclaimer
