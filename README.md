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
ollama pull qwen2.5:7b-instruct
LABELLENS_MODELS=real LABELLENS_LLM=ollama:qwen2.5:7b-instruct make demo   # API :8000, UI :3000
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
| dense | 82.5 | 76.7 | 88.3 | 96.7 | 45.0 | 100.0 | 153.0 | 205.0 |
| bm25 | 78.8 | 70.6 | 95.0 | 80.0 | 40.0 | 100.0 | 107.0 | 139.6 |
| hybrid | 81.2 | 74.8 | 90.0 | 88.3 | 46.7 | 100.0 | 161.6 | 357.4 |
| hybrid_rerank | 86.2 | 80.7 | 95.0 | 95.0 | 55.0 | 100.0 | 3121.4 | 5066.6 |

Cross-encoder reranking lifts recall@8 from 81.2 (hybrid) to 86.2, and version-change questions (G4) are at 100 thanks to version-aware routing. Latency is measured on a laptop CPU.

Answer level with `qwen2.5:7b-instruct` (100-question sample, refusal thresholds tuned on one half, scored on the other 50; latest run, `evals/report_7b_v2.txt`): balanced accuracy 82.5% (70.0% with untuned defaults), answer rate on answerable 65% (13/20, 40% with defaults), refusal of unanswerable questions 100% (30/30), citation precision 87.2%, p50 7.7 s / p95 16.5 s on a laptop. The 20 answerable test questions make this noisy: one question moves the answer rate by 5 points. Cross-drug comparison (G3) scored 0/5 on the test half; a per-drug retrieval fan-out for that case is built but only measured on retrieval (about 71% recall@8, tuned on the same questions), not yet end to end.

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
- **The model refuses some answerable questions.** The 7B model answered 65% of answerable test questions; 30% of the time it said NOT_FOUND on questions the labels do answer. It never answered an unanswerable one in the latest run (30/30 refused), but an earlier run let 2 of 30 through, so treat refusal as roughly 93-100%. The tuned gates are lenient (`max_drop_rate` 0.5, support threshold 0), so the verifier does less than it appears; tightening them is open work.
- **Slow on CPU.** Reranked retrieval is ~2.1 s p50 (20 candidates, int8), but a full answer from the 3B model takes about 2 minutes on 2 cores. A GPU fixes most of this.
- **G4 = 100% depends on template wording.** Change questions that name both versions and the section are routed straight to those versions, so every mode scores 100% on them. Free-form change questions fall back to the two newest versions and are not measured. Cross-drug questions (G3, 57%) are now the weakest category.
- **Scope.** 500 labels, Rx only, English, no images. Not a drug-interaction checker and not clinical decision support.

## Repo map

`src/labellens/ingest` (openFDA + DailyMed + SPL parsing), `index` (chunking, BM25, Qdrant), `retrieve` (filters, fusion, rerank, diffs), `answer` (prompt, LLM, verifier), `api` (FastAPI), `web/` (Next.js), `evals/` (golden set, metrics, runs), `docs/` (spec, architecture, handoffs).

## Disclaimer

LabelLens is not a medical device and does not give medical advice. It is not affiliated with or endorsed by the FDA. Label text comes from public openFDA and DailyMed data and may be incomplete, outdated or wrongly parsed. Do not use it to make decisions about any person's care.
