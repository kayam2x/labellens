# LabelLens architecture

LabelLens answers questions about FDA prescription drug labels with sentence-level citations, and refuses when the labels don't support an answer. This doc covers why it is built the way it is, what each choice cost, and the failures I found and fixed while measuring it.

## Pipeline

1. **Ingest.** openFDA label records (latest version of each `set_id`) plus older versions from the DailyMed SPL history API. Every section is mapped to its LOINC code, tables are extracted cell by cell, and everything goes into SQLite keyed by `(set_id, version)`. A content hash makes re-runs idempotent.
2. **Index.** Sections are chunked, then indexed twice: BM25 (`bm25s`) and dense vectors (`BAAI/bge-small-en-v1.5` in local-mode Qdrant).
3. **Retrieve.** A light query parser finds drug names, section names and version numbers. Filters narrow the search, BM25 and dense run in parallel, Reciprocal Rank Fusion merges them, and a cross-encoder (`BAAI/bge-reranker-base`) reorders the top 50.
4. **Answer.** A local LLM (`qwen2.5:3b` via Ollama) gets the top 8 chunks numbered `[1]..[8]` and must cite every sentence or reply `NOT_FOUND`.
5. **Verify.** Each sentence is checked against the chunk it cites. Unsupported sentences are dropped, and the answer is abstained if too many are dropped or a gate fails.
6. **Serve.** FastAPI streams the answer over SSE; the Next.js UI shows the answer, its citations, the retrieved chunks with all their scores (the audit trail), version diffs, and the eval dashboard.

## Design decisions

### Section-level chunking
Chunks follow the label's own structure: one LOINC section, cut again at numbered subsection headings ("5.1 Hepatotoxicity"), and only then windowed to 512 tokens with 64 overlap. Every chunk text starts with `"<drug names> - <section title>: "`.

- *Why:* a citation should point at something a pharmacist would recognize ("Warnings and Precautions 5.1"), not at an arbitrary 300-token window. It also makes section filters exact, and the drug-name prefix stops a passage about "the drug" from losing its subject.
- *Cost:* chunk sizes vary a lot. Some subsections are one sentence and some are many windows long. Tables are pulled out as separate chunks (markdown in `text`, the exact cells in `rows`), so a dosing table and the prose around it can be retrieved apart from each other.

### Hybrid retrieval with RRF
BM25 and dense are each strong on different questions. On the golden set BM25 wins on warnings and interactions (G1 93.3 vs 88.3 recall@8), where exact drug names and terms matter, and dense wins on dosing (G2 93.3 vs 75.0), where the wording is looser.

- *Why RRF:* the two score scales aren't comparable (BM25 is unbounded, cosine is in [-1, 1]), and RRF only uses ranks, so it needs no score normalization or weight tuning. k=60 is the standard constant.
- *Cost:* RRF alone barely beat dense (59.4 vs 59.5 recall@8). Its job here is to give the reranker a better pool of candidates, not to be the final ranking.

### Cross-encoder reranking
The reranker reads the question and each candidate together, which is where most of the quality comes from: hybrid_rerank reaches 86.7 recall@8 vs 81.5 for hybrid (2026-10-22 run, after version routing).

- *Cost:* latency. Scoring 50 candidates at 512 tokens in fp32 took about 15 s per query on 2 CPU cores. Reranking only the top 20 in int8 at 128 tokens brings p50 to 2.1 s, at a cost of a few points on G1-G3 (the reranker sees only ~90 words per chunk). `LABELLENS_RERANK_CANDIDATES` is the knob.

### Abstention as a feature
For drug labels, a wrong answer is worse than none. The system abstains when:
- the model says `NOT_FOUND` anywhere in its output,
- more than 50% of its sentences fail citation verification,
- a question about the boxed warning or contraindications doesn't cite a chunk from that section (`section_mismatch`), or
- an optional reranker-score floor isn't met (`LABELLENS_MIN_SCORE`, off by default).

Every response carries `abstain_reason`, so the UI and evals can tell *why*. Thresholds were tuned on half the sampled questions and reported on the other half. The tuned retrieval floor ended up unset, because no score cut beat "no floor": the model's own `NOT_FOUND` plus the verifier already refused every G5 question.

- *Cost:* coverage. With a 3B model, G5 refusal is 100% but only a minority of answerable questions get answered. I chose that tradeoff on purpose, and it is reported honestly instead of being tuned away.

### Local models only
Embedder, reranker and LLM all run locally (sentence-transformers + Ollama). Cost per query is $0, no label text or question leaves the machine, and the eval numbers can be reproduced without an API key.

- *Cost:* a 3B model on CPU is slow (p50 81 s per full answer) and weak at following a strict citation format. The LLM is behind an interface (`LABELLENS_LLM=ollama:<model>` or `stub`), so moving to a 7B model or a hosted model only changes config.

### Lexical citation verifier
The default verifier checks content-word overlap between the sentence and the cited chunk, and requires every number in the sentence to appear in the source. Numbers matter most for dosing, and a hallucinated "20 mg" should never pass. `LABELLENS_VERIFIER` selects the mode: `lexical` (default, also when unset), `hybrid`, or `nli`. The deployed default stays `lexical`. The scorer is resolved once when `Answerer` is built, so a model is never reloaded per request, and the NLI code is only imported when `hybrid` or `nli` is asked for.

- *`hybrid`:* Stage 2 NLI plumbing behind the Stage 1 rule layer. Stage 1 is the lexical scorer above (quantities, negation, direction, content-word overlap) and runs on every sentence. Stage 2 (`answer/nli.py`, `HybridScorer`) runs only on sentences Stage 1 passed or found ambiguous. A Stage 1 veto, a "not mentioned in the sources" gap sentence, or a clearly low-overlap sentence never reaches the NLI model, and an NLI contradiction vetoes a sentence Stage 1 passed. It uses the same `LABELLENS_SUPPORT_THRESHOLD` (0.6) as `lexical`.
- *`nli`:* NLI only, no rule layer, with its own 0.5 threshold. `hybrid` and `nli` both need `sentence-transformers` and load a local cross-encoder (default `cross-encoder/nli-deberta-v3-xsmall`, set by `LABELLENS_NLI_MODEL`).
- *Not yet measured:* real NLI quality is unmeasured until the v2 tune replay. With `LABELLENS_MODELS=fake` the NLI backend is a deterministic stand-in (`FakeNLI`) that tests use, so passing tests say nothing about NLI accuracy. Until that replay, `hybrid` is plumbing, not a result.

### Offline drug-name normalization
Questions name drugs as brands, salt forms or mixed case ("Glucophage", "metformin HCl"). `retrieve/normalize.py` (`DrugNormalizer`, called from `parse_query` in `retrieve/query.py`) maps these to a canonical ingredient and a filter key. It is deterministic and offline: no network call and no model. The dictionary is built from the indexed labels' (brand, generic) pairs plus a curated table in `retrieve/drug_aliases.py`. Spec: `docs/spec-rxnorm-normalize.md`.

The scope gate (`answer/scope.py`, `ScopeGate.check`) uses the same alias table. A known brand alias, in any case ("max xarelto dose"), is refused as an unknown drug when its ingredient's label was not retrieved (and the alias is not itself an indexed drug name or present in the retrieved text). A brand alias passes when its ingredient's label was retrieved.

Tune-split retrieval replay, `evals/replay_rxnorm_tune.json`: recall@8 unchanged on hybrid_rerank, n=13, MRR -0.038 from one combination question.

## Failure modes found and fixed

### 1. Citations the verifier couldn't read
**Symptom:** the first real run answered only 20-30% of answerable questions. Most of those "abstentions" were not the model refusing.
**Cause:** qwen2.5:3b cited in styles the parser didn't expect: leading markers (`[1][2] The label says...`), parentheses `(1)`, ranges `[1-3]`, `[Source 1]`. The splitter broke sentences after `]`, so a leading `[1][2]` was split off from the sentence it belonged to. That sentence then counted as uncited and got dropped. A bare `[n]` placeholder echoed from the prompt even scored as "supported."
**Fix:** `normalize_citations()` rewrites every variant to `[n]` and leaves things like `(2 tablets)` or `(86°F)` alone. `parse_answer()` attaches markers to the right sentence (forward in leading style, backward in trailing style), strips list enumerators whose digits used to trip the number check, and skips marker-only fragments. The prompt also gained a one-shot example, and an answer with no parseable citation gets one repair retry.
**Effect:** re-verifying the same 100 stored model outputs offline raised answered-answerable from 7/40 to 18/40, with 0/60 G5 answered. A fresh live run did not reproduce the gain: qwen2.5:3b now says NOT_FOUND on 14/20 answerable test questions (see evals/results.md), so the remaining bottleneck is the model. The parser alone leaked 4 G5 questions, which is why the `NOT_FOUND`-anywhere and `section_mismatch` gates were added at the same time.

### 2. The latest-only version filter hid half of every "what changed" question
**Symptom:** G4 recall@8 around 10-15% in every mode, while G1/G2 were near 100%.
**Cause:** retrieval searches only the newest version of each label by default, which is correct for "what does the label say." But a G4 question's gold answer is the same section in *two* versions, so the older one could never be retrieved.
**Fix:** `route_query()` detects change questions ("what changed", "since 2023", "version 7 vs 8"). With explicit versions it searches exactly those, otherwise it searches the two newest versions per label (`n_latest=2`), combined with the drug and section filters. Other questions keep latest-only. Separately, the G4 generator now requires a substantive diff (sentences of 8+ words present in only one version), because 5 of the 60 items differed only in case or punctuation.

### 3. Filtered dense search took minutes
**Symptom:** once the index reached 42k chunks, any query with a drug or section filter took minutes in dense mode.
**Cause:** local-mode Qdrant evaluates a `HasIdCondition` filter by scanning ids in Python. That is fine at a few hundred points and unusable at tens of thousands.
**Fix:** when a filter mask is set, `Index.dense_search` does exact cosine in numpy over cached vectors instead. That is exact (no ANN error) and runs in milliseconds at this scale. At ~15k labels the right move is a Qdrant server with payload indexes (`drug_names_lc`, `section`, `version` are already stored in the payload).

## Evaluation

300 golden questions, 60 per category (G1 warnings/interactions, G2 dosing/tables, G3 cross-drug, G4 changes, G5 should-refuse), generated from templates and checked automatically: each gold section must exist and contain the answer, drug names must be unambiguous, and G4 needs a real diff. Four retrieval baselines (`bm25`, `dense`, `hybrid`, `hybrid_rerank`) run on the 240 answerable questions (G5 has no gold section). Answer-level metrics (abstention accuracy, answer rate, citation precision) come from a planned 100-question sample split into tune and test halves; the latest run collected 39 of them (see evals/results.md). CI runs a smoke eval on a fixture DB with stand-in models and `--gate evals/baseline_ci.json`, which fails if citation precision or reranked recall drops by more than 2 points on that fixture (it guards against code regressions, not real-model quality).

Known weaknesses of the evals: the set is not hand-reviewed, template questions are easier than real ones, and the answer metrics rest on 20 answerable + 13 G5 test questions in the latest run.

## What I'd do next

1. Try a 7B+ model for answers, then re-tune thresholds. Format-following is the bottleneck.
2. Hand-review 100 golden items and add free-form questions written by people.
3. Run the reranker on a GPU to win back the G1-G3 points lost by reranking only 20 candidates at 128 tokens.
4. Wire the G4 diff into `/ask`, so a change answer cites both versions explicitly.
5. Scale to all ~15k Rx labels on a Qdrant server with payload filters.
