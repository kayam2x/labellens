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
