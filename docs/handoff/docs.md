# Handoff: docs (README, ARCHITECTURE, LINKEDIN, DEMO)

## 2026-10-22 (owner: docs)
- README.md rewritten for portfolio use: one-line pitch, "Why this is hard", mermaid diagram, quickstart, results block, screenshot grid (docs/screenshots/*.png, all 8 exist), limitations, disclaimer, repo map.
- **Integrator:** the results table and the answer-level paragraph sit between `<!-- Results table ... -->` and `<!-- end results -->` in README.md. Numbers are unchanged from before; replace that block from evals/results.md after the rebuild.
- docs/ARCHITECTURE.md: design decisions (section-level chunking, RRF, cross-encoder, abstention, local models, lexical verifier) and 3 failure write-ups (citation parsing, latest-only filter -> route_query n_latest=2, Qdrant HasIdCondition scan -> numpy cosine). The numbers quoted come from evals/results.md and answer_api.md (7/40 -> 18/40 offline replay). Recheck them if the new eval run changes them.
- docs/LINKEDIN.md: ~180-word post, 4 résumé bullets, Featured blurb; all metrics are `{X}` placeholders.
- docs/DEMO.md: 60 s shot table + checklist. Citation click-to-span exists in the UI (source-panel.tsx). The UI has no retrieval-scores panel, so the audit-trail shot uses `/ask` JSON in a terminal. If web adds a scores panel, update that row.
- No code changed, so no tests were added. Check: every relative link and image path in README resolves.
