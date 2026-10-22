# Handoff: web (UI half of spec 4.5)

## Built
Next.js 15.5 (App Router) + React 19 + Tailwind v4 + shadcn-style primitives (`components.json`, `components/ui/{button,badge}.tsx`, `lib/utils.ts` cn). Lucide icons. System fonts (IBM Plex if installed), so the build needs no network.

Design: "Operate" mode per impeccable. Warm paper and ink tokens with one teal accent and a highlighter-amber `<mark>` for cited spans. No gradients, eyebrows, offset shadows, or card stacks. Surfaces are separated by tone. Light and dark are both handled through `prefers-color-scheme`.

Pages:
- `/`: chat. Streams tokens, then replaces them with the verified `answer` event, as answer_api asks. `[n]` markers turn into chips, and a citation chip row sits under each answer. The right panel loads `/label/{set_id}?version=`, finds the section by title, and highlights `citation.span` (string match, since span offsets are chunk-relative). There's an abstention state that maps `abstain_reason` to copy, plus an "Audit trail" disclosure (retrieved chunks, scores, latency, tokens) for G6. Stop button. On mobile the panel stacks below the chat.
- `/diff?set_id=&from=&to=`: renders `/diff` ops as inline del/ins per section, with status badge and LOINC.
- `/metrics`: runtime stat tiles plus a baseline table from `evals.rows` (best value per column highlighted). Falls back to `evals_markdown`, then to an empty state.

## API layer
`web/lib/types.ts` holds typed contracts for the spec 4.4/4.5 and answer_api handoff shapes. `web/lib/api.ts` has `ask()` (async generator of typed events, parses SSE from a POST), `getLabel`, `getDiff`, `getMetrics`, and `parseSSE`. `web/lib/mock.ts` has the fixtures: questions matching warfarin/fluconazole/INR get answered, and everything else abstains.

Env (see `web/.env.example`):
- `NEXT_PUBLIC_LABELLENS_API=mock|live` (default mock)
- `NEXT_PUBLIC_LABELLENS_API_URL` (default http://localhost:8000). The API's CORS defaults to `*`.

## Run
```
cd web && npm install && npm run dev        # mock
NEXT_PUBLIC_LABELLENS_API=live npm run dev  # against python -m labellens.api
npm run build                               # passes
```

## Needs from others
- **Eval builder:** to fill the table, write `evals/results.json` as `{"rows":[{"system","recall_at_8","mrr","faithfulness","answer_relevance","citation_precision","abstention_accuracy","p50_ms","p95_ms","cost_per_query"}]}`. Otherwise the page shows `results.md` raw.
- **API:** the source panel matches `citation.section` to `sections[].title` case-insensitively. If citations carry a LOINC code instead, match on `loinc_code` (one-line change in `components/source-panel.tsx`).

## 2026-10-22 web: runs against the real API (owner: web)
Verified end to end against `PYTHONPATH=src LABELLENS_MODELS=real LABELLENS_LLM=ollama:qwen2.5:3b uvicorn labellens.api.app:app --port 8000` (real index, qwen2.5:3b). Screenshots in `docs/screenshots/` (chat, abstain, diff, metrics at 1440 and 390).

**Default mode is now `live`** (`NEXT_PUBLIC_LABELLENS_API=mock` for fixtures). The nav pings `/health` and shows "Live API" or "API offline".

Contract mismatches fixed (all in `web/`):
- `citation.section` and `retrieved[].section` are **LOINC codes** (`34068-7`), not titles. `lib/format.ts` has the LOINC->title map (`sectionTitle`); the source panel matches on `loinc_code`.
- `citation.span` starts with the chunk header (`"Travoprost ... - Dosage and Administration: "`), which isn't in the section text, so `indexOf` never matched. `locateSpan()` strips the header and falls back to whitespace-insensitive matching. If it still can't align, the panel shows the span above the full section text.
- `/diff` `versions` is `string[]` with no dates. The diff page now also calls `/label/{set_id}` for brand and effective dates, and links each stored version (vN-1 -> vN).
- `effective_time` is `YYYYMMDD` -> `fmtDate`. Brand names come doubled (`PHYTONADIONE PHYTONADIONE`) -> `cleanName`.
- `retrieved[].text` is absent in the real response (made optional). `abstain_reason` gains `section_mismatch`. `raw_answer`, `repaired` and `verification` are typed and shown in the audit trail.
- `runtime.abstain_rate` is `null` before the first query (it used to crash `/metrics`).
- `/metrics`: `evals.rows` has only recall/mrr/p50/p95. The table now joins `evals.retrieval[system].recall_by_cat` (G1-G4) and renders the "End-to-end answers" and "Notes" sections of `evals_markdown` (a small markdown parser; tables, lists, **bold**, `code`). Data comes from GET /metrics; nothing is statically imported.
- SSE `: ping` keep-alive comments are ignored by `parseSSE` (tested).

UX for a 1-3 minute local model: a live elapsed timer with the stage ("Retrieving and reranking" -> "Drafting answer"), raw tokens shown muted in mono and replaced by the verified answer, examples that are known to answer on the real index (plus one G5 abstention example), and a latency note.

Design: Source Serif 4 (headings, answer and label text) + IBM Plex Sans/Mono, self-hosted through `@fontsource/*` (build needs no network after `npm install`). Inter removed. One teal accent, amber highlighter for cited spans, ins/del tints only in the diff. Selection, focus ring, caret and scrollbars are themed. Mobile: the source panel sits between the thread and the composer (45dvh) and has a Close button. Citation runs like `[1][4].` never wrap apart.

Tests: `cd web && npm test` (vitest, 10 tests: LOINC map, name/date cleanup, span alignment with the real span shape, diff versions, markdown parser, metrics row join, SSE parsing). `npm run build` passes.

Risks / open:
- The `/ask` SSE stream sends no `token` events during the long retrieve+rerank phase, only `: ping`. The UI shows a timer, not progress.
- Example set_ids for the diff page are hard-coded (`lib/api.ts` `DIFF_EXAMPLES`). If the integrator rebuilds the DB with a different subset, update them. The API has no label search endpoint; a `/labels?q=` would let the diff page search by drug name.
- `evals/results.md` Notes still describe the old citation parser (evals owner).
- Stop only abandons the stream client-side; the server keeps generating.
- Review pass 2026-10-22: metrics screenshots (metrics-1440, -1440-full, -390) were from the 2026-10-17 run; retaken against the live API with current results. Chat/abstain/diff screenshots match the current UI.
