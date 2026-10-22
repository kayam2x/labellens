# Handoff: evals (spec 4.6) + Makefile + CI

## Built
- `evals/schema.py`: the `golden.jsonl` schema (`GoldItem`: id, category G1-G5, question, answerable, gold `[{set_id, section(LOINC), version|null}]`, drugs, answer_hint, source, reviewed) plus `load_golden`/`save_golden` with validation.
- `evals/generate.py`: `python -m evals.generate --db data/labellens.db --total 60`. Template-based, seeded, offline. G1 = interactions/warnings/boxed/contraindications, G2 = dosing (renal/hepatic/pediatric/tables), G3 = a term shared by 2-3 drugs in the same section, G4 = sections whose text differs between consecutive versions (gold = both versions), G5 = fake drugs, a boxed warning on a drug that has none, off-topic. Items with `source:"hand"` or `reviewed:true` survive a regenerate.
- `evals/metrics.py`: recall@k, MRR, citation precision, abstention accuracy, percentile, `best_threshold`. Relevance = (set_id, section) match; version only when gold sets one.
- `evals/run.py`: `python -m evals.run [--llm stub|ollama[:m]] [--no-answers] [--ragas] [--gate baseline.json]`. Runs the 4 baselines (`dense`, `bm25`, `hybrid`, `hybrid_rerank`) through `labellens.retrieve.retrieve(mode=...)`, then the end-to-end Answerer. Writes `evals/results.md` and `evals/results.json` (the `/metrics` endpoint reads these). Generates golden.jsonl if missing. Falls back to StubLLM if Ollama is down and says so in the results. Ragas only runs with `--ragas` and a real LLM (`pip install -e .[evals]`).
- The `--gate` flag exits 1 if Ragas faithfulness, citation precision, or hybrid_rerank recall drops more than 2 points vs a baseline results.json.
- `Makefile`: install, ingest, index, api, web, golden, eval, test, demo.
- `.github/workflows/ci.yml`: Python 3.11 tests with stand-in models + StubLLM, an eval smoke run on the fixture DB (gated if `evals/baseline_ci.json` is committed), and a web typecheck job.

## Tests
`LABELLENS_MODELS=fake python -m pytest -q tests/test_evals.py` (6 pass). `make test` runs all 39 and they pass.

## Must know
- The current `evals/golden.jsonl` and `results.md` come from the **3 synthetic fixture labels**, with stand-in embedder/reranker and StubLLM, so there are 21 items, not 60. The numbers mean nothing yet. Once real data and HF models are available: `make ingest index golden eval`.
- Answer/API: `results.json -> answers.suggested_min_score` is the G5-tuned value for `LABELLENS_MIN_SCORE`. Re-derive it with the real reranker.
- Spec target is 300 items (60 per category). Run `--total 300` on the full data, then spot-check and set `reviewed:true`.
- Qdrant prints a harmless `__del__` ImportError when the interpreter shuts down.
- No good pip library covered label-specific golden generation. Ragas' testset generator needs an LLM, so the templates are the offline default. Metrics are about 40 lines, so I didn't add a dependency like ranx for them.

## Real data run (2026-10-17)
- 500 real Rx labels ingested from the openFDA API (no paging bugs hit). 33,539 chunks.
- `evals.generate` now over-generates 3x and runs `validate()` (drops items whose gold section is missing or lacks the answer, ambiguous drug names, bad G5s). 240 items: G1/G2/G3/G5 = 60 each, G4 = 0.
- Blocked: HF weight CDN (stand-in models used), DailyMed (no G4), Ollama (StubLLM). See evals/results.md.

## G4 (2026-10-17)
- 60 G4 items over 43 labels, consecutive stored versions. Gold = the same LOINC section in both versions, each with a `section_id` (`{set_id}:{version}:{loinc}`); `answer_hint` is a sentence added (or removed) between the versions.
- `section_diff()` ignores case/punctuation/spacing and moved text; package label, Recent Major Changes, unclassified and references are skipped.
- `validate()` G4 checks: two gold entries, same set_id+section, consecutive versions, a real substantive change, hint in exactly one version, unambiguous drug name, both version numbers in the question.
- `python -m evals.generate --only G4 --count 60` regenerates one category and keeps every other item untouched.

## Eval-set hardening (2026-10-22)
- **G4 substantive diffs.** `section_diff()` now compares on words only (`_bare`: case, punctuation, spacing and sentence boundaries stripped) and a sentence counts only if it has >= 8 words (`G4_MIN_WORDS`) and its bare form is absent from the other version. `g4_hint()` picks the hint from those changed sentences only. `_validate_g4` adds: `g4_no_hint`, `g4_hint_too_short`, `g4_hint_not_a_change` (normalized presence in exactly one version), `g4_hint_not_in_diff`. Regenerated with `python -m evals.generate --only G4 --count 60`: 60 G4 items over 43 labels, 0 fail an independent re-check; G1/G2/G3/G5 lines are byte-identical to before. G4 ids were reassigned, so the 5 weak items listed in results.md (g4-0006 etc.) no longer exist.
- **LLM-judge faithfulness** (`evals/judge.py`, Ragas-style): judge splits the answer into claims (citation markers stripped), then marks each claim supported/not against only the cited chunks' full text; faithfulness = supported/claims, averaged over answered questions. Ollama `/api/chat`, `format: json`, temperature 0, default `qwen2.5:3b`. Opt-in: `python -m evals.run --judge [ollama:model]`. Missing verdicts count as unsupported. `run.py` now captures the retrieved chunks per question (rows had empty `contexts` before; Ragas got empty contexts too) and stores `cited_contexts`. The gate uses judge faithfulness, falling back to Ragas.
- **Review sample:** `python -m evals.review [--n 40 --seed 13]` writes `evals/review_sample.md` (stratified, question + gold section excerpt around the hint + hint, OK/BAD boxes).
- **results.json schema v2** (documented in the `evals/run.py` docstring): adds `schema_version`, `judge`, `env.judge` and `rows` = flat per-system `EvalRow`s matching `web/lib/types.ts` (`recall_at_8`, `mrr`, `faithfulness`, `citation_precision`, `abstention_accuracy`, `p50_ms`, `p95_ms`, `cost_per_query`; rates 0-1). The web /metrics table previously showed nothing because `rows` was missing. `python -m evals.run --refresh` adds `rows` to an existing results.json without rerunning or touching results.md (done for the current file).
- Tests: `tests/test_evals.py` 11 pass (new: substantive diff, G4 hint-only-in-changed-text, case-only hint rejected, judge with fake chat, review export, rows/schema in the e2e run).
- **Integrator:** the current results.json/results.md retrieval numbers were computed on the OLD G4 items; rerun `LABELLENS_MODELS=real python -m evals.run --no-answers` after the index rebuild to refresh G4 recall.
- Live judge smoke (4 real qwen2.5:3b answers from answers_raw.jsonl, cited sections from the DB): ran end to end, 11 claims, but ~200 s per answer on this shared CPU and 1 of 4 hit the 180 s request timeout (counted in `errors`). The 3B judge also marked a near-verbatim claim unsupported, so expect it to under-score; use it on a sample (e.g. the 100-question tune set) and as a trend, not an absolute.

## Integration run (2026-10-22, integrator)
- Index rebuilt (42,405 chunks, ~2 h on 2 cores). Retrieval evals rerun on the regenerated G4: hybrid_rerank 86.7 recall@8 (G4 100), p50 2.1 s. See evals/results.md.
- `tune.replay()` now mirrors the pipeline's NOT_FOUND-anywhere and `section_mismatch` gates (`section_gate_ok`, test `test_tune_replay_applies_new_gates`); `collect` stores `repaired`, uses a 300 s read timeout and records Ollama errors as flagged abstentions instead of crashing.
- Answer re-collection is PARTIAL (39/100: test-half answerable complete, 13/30 test G5, 6 tune G5). Old raw data kept as `answers_raw_v1.jsonl` / `tune_results_v1.json`. `python -m evals.tune collect` resumes; `tune report` needs the full 100 before its tuning numbers mean anything.
- Judge faithfulness not run (too few answers, ~200 s each).
- Don't run evals in parallel on this box: one OOM kill during collect.

## Review pass (2026-10-22, skeptical reviewer)
- `evals.tune report` split the *collected* rows, so with a partial collection questions moved between tune and test halves and the published test-half numbers could not be reproduced by the documented command. It now splits the full planned sample (`split_ids`), skips tuning when the tune half is incomplete (uses shipped defaults, `"tuned": false`), and records `collected`, `all_g5_defaults`, `not_found_rate.test_answerable`, `repaired`, `errors`. `evals/tune_results.json` is regenerated from the 39-row run and is now the source for every answer number in results.md / README (previous run stays in `tune_results_v1.json`).
- Corrected numbers: answer latency p50/p95 139/238 s -> 141/247 s, tokens/query 3011 -> 3118 (all 39 rows). "Gold section in context" for 12/14 NOT_FOUND holds at label+section level; exact gold version only 5/14.
- CI gate was a no-op: `evals/baseline_ci.json` did not exist, so `--gate` was never passed. Added it (fixture DB + fake models, deterministic: recall 1.0, citation precision 0.6875); the gate passes against itself.
- Test added: `test_tune_split_ids_come_from_full_planned_sample`.
