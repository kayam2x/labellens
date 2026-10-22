# LabelLens

**Ask a question about an FDA drug label. Get an answer where every sentence cites the exact label section and version, or a clear "not found in the labels."**

> **Not medical advice.** LabelLens is a portfolio and research project. Answers can be wrong or out of date. Always check the official label and talk to a clinician or pharmacist.

![Chat view with cited answer](docs/screenshots/chat-1440.png)

## Why this is hard

- **The labels are messy.** FDA labels ship as SPL (Structured Product Labeling) XML. The section headings are free text, the numbering differs from label to label, and older labels use a different layout ("Warnings" vs "Warnings and Precautions"). LabelLens maps every section to its LOINC code, so "boxed warning" means the same thing on every label.
- **Labels change over time.** One drug can have many label versions. A good answer has to come from the right version, and "what changed?" questions need two versions side by side. Every version is stored, keyed by `set_id` + `version`, and nothing is overwritten.
- **The tables matter.** Dosing for renal impairment, pediatric weight bands, and interaction tables often exist only as tables. They are extracted cell by cell and indexed as their own chunks, so a dosing question can hit the table directly.
- **Grounding is safety-critical.** A fluent answer that is a little wrong is worse than no answer at all. Each sentence of the answer is checked against the passage it cites. Unsupported sentences are dropped, and if too much gets dropped, or retrieval is weak, the system abstains.

## Architecture

```mermaid
flowchart LR
  subgraph Ingest
    A[openFDA labels] --> B[parse SPL sections<br/>LOINC map + tables]
    A2[DailyMed version history] --> B
    B --> C[(SQLite<br/>labels, sections, tables)]
  end
  subgraph Index
    C --> D[section-level chunks<br/>split at subsections]
    D --> E[BM25 bm25s]
    D --> F[dense bge-small<br/>Qdrant local]
  end
  subgraph Answer
    Q[question] --> P[query parse<br/>drugs, sections, versions]
    P --> E & F
    E & F --> R[RRF fusion]
    R --> K[cross-encoder rerank<br/>bge-reranker-base]
    K --> L[local LLM<br/>Ollama qwen2.5]
    L --> V[citation verifier<br/>+ abstention gates]
  end
  V --> API[FastAPI<br/>/ask SSE, /label, /diff, /metrics]
  API --> W[Next.js UI]
  C --> EV[evals: 300-item golden set<br/>4 retrieval baselines]
```

Design decisions, tradeoffs and the bugs found along the way are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Needs Python 3.11+, Node 20+ and [Ollama](https://ollama.com).

```bash
git clone <this repo> && cd labellens
make install                      # Python + web deps
make ingest                       # 500 Rx labels from openFDA
make history                      # older label versions from DailyMed (for "what changed")
make index                        # BM25 + dense indexes
ollama pull qwen2.5:3b
LABELLENS_MODELS=real LABELLENS_LLM=ollama:qwen2.5:3b make demo   # API :8000, UI :3000
```

Evals and tests:

```bash
make golden    # draft the golden question set
make eval      # writes evals/results.md and evals/results.json
make test      # offline: stand-in models + stub LLM
```

Fully offline mode (no model downloads): `LABELLENS_MODELS=fake LABELLENS_LLM=stub`.

## Results

<!-- Results table: maintained by the integrator from evals/results.md. Do not edit numbers here by hand. -->

300 auto-validated golden questions (60 per category) over 500 openFDA Rx labels plus 114 older DailyMed versions of 60 of them (42,405 chunks). Embedder `BAAI/bge-small-en-v1.5`, reranker `BAAI/bge-reranker-base` (int8), answers by `qwen2.5:3b` via Ollama on 2 CPU cores. Full details and caveats in [evals/results.md](evals/results.md).

| Mode | Recall@8 | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense | 82.6 | 76.4 | 88.3 | 96.7 | 45.6 | 100.0 | 271.2 | 359.2 |
| bm25 | 78.3 | 70.4 | 95.0 | 78.3 | 40.0 | 100.0 | 112.5 | 178.0 |
| hybrid | 81.5 | 74.9 | 90.0 | 90.0 | 46.1 | 100.0 | 274.7 | 370.1 |
| hybrid_rerank | 86.7 | 81.7 | 93.3 | 96.7 | 56.7 | 100.0 | 2105.0 | 2438.4 |

Since the previous run: reranked recall@8 69.3 -> 86.7, version-change questions (G4) 15 -> 100, reranked p50 latency 15 s -> 2.1 s.

Answer level (held-out test half, shipped gates; partial re-collection, see results.md): G5 refusal 100% (13/13), answer rate on answerable 20% (4/20), citation precision 58.3%, p50 141 s (`evals/tune_results.json`). The small model now says NOT_FOUND on 70% of answerable questions even with the gold section in context; that, not citation parsing, is the current bottleneck.

<!-- end results -->

G1 warnings and interactions, G2 dosing and tables, G3 cross-drug comparison, G4 changes between versions, G5 questions that should be refused.

## Screenshots

| | Desktop | Mobile |
|---|---|---|
| Cited answer | ![chat](docs/screenshots/chat-1440.png) | ![chat mobile](docs/screenshots/chat-390.png) |
| Abstention | ![abstain](docs/screenshots/abstain-1440.png) | ![abstain mobile](docs/screenshots/abstain-390.png) |
| Version diff | ![diff](docs/screenshots/diff-1440.png) | ![diff mobile](docs/screenshots/diff-390.png) |
| Eval dashboard | ![metrics](docs/screenshots/metrics-1440.png) | ![metrics mobile](docs/screenshots/metrics-390.png) |

## Limitations

- **The golden set is template-generated and auto-validated, not hand-reviewed.** Template questions are more lexical than real ones, so G1/G2 recall near 100% overstates real-world performance.
- **Small, partial sample for answer metrics.** The plan is 100 questions (50 tune, 50 test); the latest run collected only 39 (the test half's 20 answerable + 19 G5), so thresholds were not re-tuned. One question moves the answer rate by 5 points.
- **The 3B model abstains a lot.** It is safe (no G5 question was answered) but it answers only a minority of answerable questions. A 7B+ model is the obvious next step.
- **Slow on CPU.** Reranked retrieval is ~2.1 s p50 (20 candidates, int8), but a full answer from the 3B model takes about 2 minutes on 2 cores. A GPU fixes most of this.
- **G4 = 100% depends on template wording.** Change questions that name both versions and the section are routed straight to those versions, so every mode scores 100% on them. Free-form change questions fall back to the two newest versions and are not measured. Cross-drug questions (G3, 57%) are now the weakest category.
- **Scope.** 500 labels, Rx only, English, no images. Not a drug-interaction checker and not clinical decision support.

## Repo map

`src/labellens/ingest` (openFDA + DailyMed + SPL parsing), `index` (chunking, BM25, Qdrant), `retrieve` (filters, fusion, rerank, diffs), `answer` (prompt, LLM, verifier), `api` (FastAPI), `web/` (Next.js), `evals/` (golden set, metrics, runs), `docs/` (spec, architecture, handoffs).

## Disclaimer

LabelLens is not a medical device and does not give medical advice. It is not affiliated with or endorsed by the FDA. Label text comes from public openFDA and DailyMed data and may be incomplete, outdated or wrongly parsed. Do not use it to make decisions about any person's care.
