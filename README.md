# LabelLens

![license: MIT](https://img.shields.io/badge/license-MIT-blue) ![python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue) ![tests: make test, offline](https://img.shields.io/badge/tests-make%20test%20(offline)-blue) ![status: research prototype](https://img.shields.io/badge/status-research%20prototype-orange)

**Ask a question about a prescription drug. Get an answer where every sentence cites the exact US FDA label section and version it came from, or a plain "not found in the labels".**

> **Research prototype. Not medical advice. Not for clinical decisions. Answers come only from FDA labels, with citations.**
> Answers can be wrong or out of date. Not affiliated with or endorsed by the FDA. Check the official label and ask a clinician or pharmacist.

Pharmacist or clinical researcher feedback: open a GitHub issue or email kayam2x@gmail.com.

![LabelLens web UI. Top: a metformin starting-dose answer with citation chips to the Dosage and Administration label section and version, and the cited sentence highlighted in the source panel. Bottom: a plain "Not found in the labels" refusal.](docs/assets/labellens-demo.png)

*A nonclinical research prototype over US FDA drug labels: one cited answer (top) and one refusal (bottom), captured from the local UI.*

![LabelLens answering a drug-label question with a highlighted citation](docs/demo.gif)

**Try the interactive architecture:** [kayam2x.github.io/labellens/architecture](https://kayam2x.github.io/labellens/architecture/)

Architecture diagram built with React Flow (xyflow.com).

## Three numbers

- **86.2% recall@8.** The right label section is in the top 8 results for 86.2% of 240 answerable questions (hybrid search plus reranking). Source: `evals/results.md`.
- **30 of 30 refusals.** On the held-out half of the answer test, the model refused all 30 unanswerable questions. Source: `evals/report_7b_v2.txt`.
- **87.2% citation precision.** Of the 13 answerable held-out questions it answered, 87.2% of the citations pointed at the expected section. Answer-level, section match, 13 answered questions, threshold 0.0: it counts distinct cited passages per answer against the gold set_id, section and version, so it does not show that every cited passage supports every sentence. The demo's default support threshold is 0.6, not the tuned 0.0 this number was scored at. At 0.6 the same held-out run answered 8 of 20 answerable questions, with 85.4% citation precision on those 8. Source: `evals/report_7b_v2.txt`.

The answer-level numbers come from a 100-question sample (`qwen2.5:7b-instruct`). I tuned the refusal thresholds on 50 questions and scored the other 50. Of those 50, 20 had answers in the labels and 30 did not. One question moves the answer rate by 5 points.

## Quickstart

Needs Python 3.11+, Node 20+ and [Ollama](https://ollama.com) running (`brew services start ollama` on a Mac).

```bash
git clone https://github.com/kayam2x/labellens.git && cd labellens && make install
ollama pull qwen2.5:7b-instruct
make demo      # API on :8000, UI on :3000
```

The first `make demo` downloads 500 labels from openFDA and builds the search indexes, then loads the models. Give it a minute; the page shows "Warming up" until it is ready. It stops with a clear message if Ollama is not reachable or the model is not pulled. For the "what changed between versions" questions, also run `make history` once. `make test` runs the offline test suite with stand-in models.

## How it works

1. **Ingest.** Pull labels from openFDA and older versions from DailyMed. Parse the SPL XML and map every section to its LOINC code, so "boxed warning" means the same thing on every label.
2. **Index.** Split labels into section-level chunks. Build a BM25 index and a dense index (`bge-small-en-v1.5`, Qdrant).
3. **Retrieve.** Read the question for drug names, sections and versions. Search both indexes and fuse the results.
4. **Rerank.** A cross-encoder (`bge-reranker-base`) picks the top 8 passages.
5. **Answer.** A local model (`qwen2.5:7b-instruct` through Ollama) writes an answer with `[n]` citations.
6. **Verify.** Check each sentence against the passage it cites. Drop unsupported sentences. Refuse if too many drop or retrieval is weak.

Every label version is stored by `set_id` and `version`, so "what changed?" questions compare two versions. Design choices and bugs found along the way: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Known limitations

- It refuses some questions it should answer. It answered 13 of 20 answerable held-out questions (65%). On the rest, the 7B model said NOT_FOUND.
- Cross-drug questions are the weak spot. "Which of A, B and C mention X" gets 55.0% recall@8 (60 questions) and scored 0 of 5 at answer level. A per-drug retrieval fix was tried on a re-run of those same five questions, which I had already looked at, so it is not evidence the fix works. Details in [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md).
- The question set is generated from templates, and nobody has hand-checked all 300 questions. Template questions share words with the labels, so the retrieval scores on G1, G2 and G4 (95.0, 95.0 and 100.0) are too high for real users.
- The tuned refusal gates are loose (support threshold 0, up to half the sentences may be dropped), so the citation check catches less than it sounds like.
- A long list of passages can all be cited on one sentence. The model sometimes cites every retrieved passage after every clause, and the verifier only removes passages that fail its word-overlap check. The UI collapses long runs of chips, but the underlying citations are unchanged.
- It is slow on a laptop. Answers take 7.7 s at the median and 16.5 s at the 95th percentile (100 questions, `evals/report_7b_v2.txt`).
- Scope is small. 500 prescription labels, English only, no images. It does not check drug interactions and is not for clinical decisions.

## Repo map

- `src/labellens/ingest` (openFDA, DailyMed, SPL parsing), `index` (chunking, BM25, Qdrant), `retrieve` (filters, fusion, rerank, diffs), `answer` (prompt, LLM, verifier, abstention), `api` (FastAPI), `mcp_server.py` ([docs/MCP.md](docs/MCP.md))
- `web/`: Next.js UI (ask, version diff, metrics, interactive architecture)
- `evals/`: question set, metrics, run and report scripts, and the result files every number above comes from
- `tests/`: pytest suite, runs offline with `LABELLENS_MODELS=fake`
- `docs/`: spec, architecture, error analysis, demo script

## License

MIT, see [LICENSE](LICENSE). Label text comes from public openFDA and DailyMed data and may be incomplete, outdated or wrongly parsed.
