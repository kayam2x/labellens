# LabelLens: project rules for Claude Code

Cited Q&A over FDA drug labels. Hybrid BM25 + dense retrieval, cross-encoder rerank, forced [n] citations, citation verifier, abstention gates, label version diffs, 300-question eval harness, Next.js UI, MCP server. Reference tool only, never clinical decision support. US FDA labels only.

## Hard rules
- Nothing publishes, pushes, deploys, posts or emails without the owner saying yes in this chat. That includes `git push` and changing repo visibility.
- Every number in the README, docs or posts must come from a file in `evals/`. Never round up, never mix runs. State the sample size next to each number.
- Tune on the tune half, report the test half. Never tune on the test half.
- No secrets in code, docs or git history. Run a secret scan before any push.
- Run evals with `taskpolicy -b`, one at a time, never two model jobs in parallel.

## Run it
```
source .venv/bin/activate
PYTHONPATH=src LABELLENS_MODELS=fake python -m pytest tests -q     # fast, no models
make api                       # API on :8000 (needs Ollama running with qwen2.5:7b-instruct)
cd web && npm run dev          # UI on :3000
```
Eval commands live in the Makefile and `evals/` (retrieval: `python -m evals.run`; answer level: `evals/tune.py collect` then `report`). Check `make help` or the Makefile before running.

## Layout
- `src/labellens/`: the package. `ingest/` (DailyMed labels), `index/` (BM25 and dense indexes), `retrieve/` (hybrid retrieval, rerank, cross-drug fan-out), `answer/` (generation, citation verifier, abstention), `api/` (HTTP API), `mcp_server.py`.
- `web/`: Next.js UI.
- `evals/`: golden set, metrics, run and report scripts, and the result files that README numbers come from.
- `tests/`: pytest suite. Runs without models when `LABELLENS_MODELS=fake`.
- `docs/`: spec, architecture, MCP notes, error analysis.
- `data/`: downloaded labels and indexes (gitignored).
- `Makefile`: install, ingest, index, api, web, eval and test targets.
