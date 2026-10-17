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
