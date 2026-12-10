# LabelLens

LabelLens answers questions about FDA drug labels. Every sentence in an answer cites the label section and version it came from. If the labels do not support an answer, it says "not found in the labels" instead of guessing.

> **Research prototype. Not medical advice. Not for clinical decisions. Answers come only from FDA labels, with citations.**
> Answers can be wrong or out of date. Check the official label and ask a clinician or pharmacist.

![A cited answer from the 7B model, with the source section highlighted](docs/screenshots/chat-1440.png)

## Three numbers

- **86.2% recall@8.** The right label section is in the top 8 results for 86.2% of 240 answerable questions (hybrid search plus reranking). Source: `evals/results.md`.
- **30 of 30 refusals.** On the held-out half of the answer test, the model refused all 30 unanswerable questions. An earlier run refused 28 of 30. Source: `evals/report_7b_v2.txt`, `evals/report_7b_prev.txt`.
- **87.2% citation precision.** Of the 13 answerable held-out questions it answered, 87.2% of the citations pointed at the expected section. Answer-level, section match, 13 answered questions, threshold 0.0: it counts distinct cited passages per answer against the gold set_id, section and version, so it does not show that every cited passage supports every sentence. The demo's default support threshold is 0.6, not the tuned 0.0 this number was scored at. Source: `evals/report_7b_v2.txt`.

The answer-level numbers come from a 100-question sample (`qwen2.5:7b-instruct`). I tuned the refusal thresholds on 50 questions and scored the other 50. Of those 50, 20 had answers in the labels and 30 did not. One question moves the answer rate by 5 points.

## Known limitations

- It refuses some questions it should answer. It answered 13 of 20 answerable held-out questions (65%). On the rest, the 7B model said NOT_FOUND.
- Cross-drug questions are the weak spot. "Which of A, B and C mention X" gets 55.0% recall@8 (60 questions) and scored 0 of 5 at answer level. A per-drug retrieval fix answered 5 of 5 on a re-run, but that is five questions I had already looked at, and "answered" does not mean "correct". Details in [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md).
- The question set is generated from templates. Nobody has hand-checked all 300 questions. Template questions share words with the labels, so the near-100% scores on G1, G2 and G4 are too high for real users.
- The tuned refusal gates are loose (support threshold 0, up to half the sentences may be dropped), so the citation check catches less than it sounds like.
- It is slow on a laptop. Answers take 7.7 s at the median and 16.5 s at the 95th percentile (100 questions, `evals/report_7b_v2.txt`).
- Scope is small. 500 prescription labels, English only, no images. It does not check drug interactions and is not for clinical decisions.

## How it works

![Six steps: ingest, index, retrieve, rerank, answer, verify](docs/architecture.png)

Interactive version: run make demo and open localhost:3000/architecture

1. Ingest. Pull labels from openFDA and older versions from DailyMed. Parse the SPL XML and map every section to its LOINC code, so "boxed warning" means the same thing on every label. Tables are extracted cell by cell.
2. Index. Split labels into section-level chunks. Build a BM25 index and a dense index (`bge-small-en-v1.5`, Qdrant).
3. Retrieve. Read the question for drug names, sections and versions. Search both indexes and fuse the results.
4. Rerank. A cross-encoder (`bge-reranker-base`) picks the top 8 passages.
5. Answer. A local model (`qwen2.5:7b-instruct` through Ollama) writes an answer with `[n]` citations.
6. Verify. Check each sentence against the passage it cites. Drop unsupported sentences. Refuse if too many drop or retrieval is weak.

Every label version is stored by `set_id` and `version`, so "what changed?" questions compare two versions. The diagram source is in [docs/architecture.mmd](docs/architecture.mmd). Design choices and bugs found along the way are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results

300 generated questions, 60 in each of five groups, over 500 openFDA labels plus 114 older DailyMed versions. Retrieval scores do not depend on the answer model. Full table and caveats: [evals/results.md](evals/results.md).

- G1: warnings and interactions
- G2: dosing and tables
- G3: comparison across drugs
- G4: changes between versions
- G5: questions that should be refused (not scored for retrieval)

| Mode | Recall@8 | MRR | G1 | G2 | G3 | G4 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| dense | 82.5 | 76.7 | 88.3 | 96.7 | 45.0 | 100.0 | 153.0 | 205.0 |
| bm25 | 78.8 | 70.6 | 95.0 | 80.0 | 40.0 | 100.0 | 107.0 | 139.6 |
| hybrid | 81.2 | 74.8 | 90.0 | 88.3 | 46.7 | 100.0 | 161.6 | 357.4 |
| hybrid_rerank | 86.2 | 80.7 | 95.0 | 95.0 | 55.0 | 100.0 | 3121.4 | 5066.6 |

Reranking lifts recall@8 from 81.2 to 86.2, and costs about 3 seconds per query on a laptop CPU. G4 is 100 for every mode because questions that name both versions skip search and go straight to those versions.

Answer level, `qwen2.5:7b-instruct`, 50 held-out questions (`evals/report_7b_v2.txt`):

| Metric | Tuned thresholds | Default thresholds |
|---|---|---|
| Balanced accuracy | 82.5% | 70.0% |
| Answered, of 20 answerable | 13 (65%) | 8 (40%) |
| Refused, of 30 unanswerable | 30 | 30 |
| Citation precision | 87.2% (13 answered) | 85.4% (8 answered) |

<details>
<summary>Quickstart</summary>

Needs Python 3.11+, Node 20+ and [Ollama](https://ollama.com).

```bash
git clone https://github.com/kayam2x/labellens.git && cd labellens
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

Offline mode, with no model downloads: `LABELLENS_MODELS=fake LABELLENS_LLM=stub`.

</details>

## Screenshots

| | Desktop | Mobile |
|---|---|---|
| Cited answer | ![chat](docs/screenshots/chat-1440.png) | ![chat mobile](docs/screenshots/chat-390.png) |
| Abstention | ![abstain](docs/screenshots/abstain-1440.png) | ![abstain mobile](docs/screenshots/abstain-390.png) |
| Version diff | ![diff](docs/screenshots/diff-1440.png) | ![diff mobile](docs/screenshots/diff-390.png) |
| Eval dashboard | ![metrics](docs/screenshots/metrics-1440.png) | ![metrics mobile](docs/screenshots/metrics-390.png) |

The mobile screenshots and the abstention, diff and dashboard views come from an earlier build.

## About

Built with AI coding assistants. Design, evals and error analysis by Kayam Dhungana.

## Repo map

`src/labellens/ingest` (openFDA, DailyMed, SPL parsing), `index` (chunking, BM25, Qdrant), `retrieve` (filters, fusion, rerank, diffs), `answer` (prompt, LLM, verifier), `api` (FastAPI), `web/` (Next.js), `evals/` (question set, metrics, runs), `docs/` (spec, architecture, handoffs).

## Disclaimer

LabelLens is not a medical device and does not give medical advice. It is not affiliated with or endorsed by the FDA. Label text comes from public openFDA and DailyMed data and may be incomplete, outdated or wrongly parsed. Do not use it to make decisions about anyone's care.
