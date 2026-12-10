# Handoff: /architecture page

## Objective
Interactive pipeline diagram in the web app (React Flow). Nine clickable stages in six columns. Each shows what it does, its source file and line, and the measured number it contributes, with file name and sample size.

## State
Built, typechecked, unit-tested, production build passes. Branch `feat/arch`, committed, not pushed. Viewed once in headless Chrome (default state only). Not exercised by hand in a browser: clicking nodes, arrow keys, narrow screens.

## Layout
Columns: Index (Ingest over Chunking), Retrieve (BM25 over Dense, parallel), Fuse (RRF), Rerank, Generate (LLM), Check (Verifier over Abstain gate). Rerank is selected on load because the recall-for-latency trade is the point of the page. Arrow keys step through stages. The page forces dark on `<html>` (`.force-dark`) only while mounted.

## Where numbers come from (nothing typed by hand)
- Retrieval nodes (BM25, Dense, RRF, Rerank): `evals.retrieval` from `GET /metrics` = `evals/results.json`, written by the same `python -m evals.run` as `results.md`. A test checks the two files agree row by row. When Terminal 1 regenerates after the 300-run, the page changes with no code edit.
- LLM, Verifier, Abstain gate: `answers_v2` from `GET /metrics` = `evals/report_7b_v2.txt`, held-out test split (n=50) unless the label says otherwise. The 53.7% abstention number from the old untuned run is never shown (tested).
- Ingest, Chunking: no eval isolates them, so the page says so.
- Mock mode (`NEXT_PUBLIC_LABELLENS_API=mock`) or API down: no numbers, with a message. Mock fixture numbers are not measurements.
- Rounding: `fixed1()` rounds exact ties to even, like Python. Plain `toFixed` printed 81.3 and 86.3 where results.md says 81.2 and 86.2.

## Changed files
- `src/labellens/api/app.py`: `/metrics` also returns `answers_v2` and `answers_v2_file` (constant `ANSWERS_V2_FILE`). Existing `answers` (report_7b.txt) is untouched, so `/metrics` page behaviour is unchanged.
- `tests/test_api.py`: one new test for those fields.
- `web/lib/arch.ts` (stages, copy, `stageMetrics`), `web/lib/arch.test.ts` (32 tests), `web/lib/types.ts`.
- `web/app/architecture/page.tsx`, `web/components/arch/{arch-flow,stage-node,detail-panel}.tsx`, `web/components/nav.tsx`, `web/app/globals.css`.
- `web/package.json`: adds `@xyflow/react` 13.0.3 (MIT). The prop is `forceColorMode`, not v12's `colorMode`.

## Verification
- `cd web && npx tsc --noEmit && npm test && npm run build`: pass (42 tests).
- `PYTHONPATH=src LABELLENS_MODELS=fake python -m pytest tests -q`: 125 passed, 2 skipped.
- Tests also check every source file exists and the named symbol is on the stated line, and that node copy has no typed percentages or latencies.
- Copy went through clean-user-facing-text: score 0.235, tier low, no hidden Unicode, so no rewrite.

## Unresolved, worth your attention
1. **Verifier support threshold is 0.0** in `report_7b_v2.txt` (`chosen.LABELLENS_SUPPORT_THRESHOLD`). In `verify()` a sentence passes if its score is at least the threshold, so at 0.0 any sentence with a valid citation passes, including a wrong-drug one (score 0.0). The 94.5% `verifier_support_raw` is therefore a citation-presence rate over all 100 questions, not entailment, and the page labels it that way. Re-tuning with a floor above 0 is worth a look.
2. **Retrieval-score gate is off** in that report (`LABELLENS_MIN_SCORE` null). The Abstain gate copy says "when one is set".
3. **RRF alone (81.2%) is below Dense alone (82.5%).** The page says so. Rerank carries the retrieval gain.
4. The v2 report covers 100 questions (50 tune, 50 test), 13 answered in the test half. Citation precision is indicative only.
5. After the full 300-run, `/metrics` still reads `report_7b_v2.txt`. Change `ANSWERS_V2_FILE` once a newer answer report exists.
6. Style follows existing tokens. The 3 reference screenshots from 21st.dev had not arrived, so no styling was matched to them.
7. Node cards are hand-built with Tailwind, not the React Flow shadcn `BaseNode` (it would add registry code for little gain).

## Next action
Look at it in a normal browser and click through all nine nodes. Send the screenshots if you want the look matched. Re-check numbers after Terminal 1 finishes the 300-run.
