# LabelLens: project rules for Claude Code

Cited Q&A over FDA drug labels. Hybrid BM25 + dense retrieval, cross-encoder rerank, forced [n] citations, citation verifier, abstention gates, label version diffs, 300-question eval harness, Next.js UI, MCP server. Owner: Kayam. Portfolio and LinkedIn project for AI Engineer roles. Reference tool only, never clinical decision support. US FDA labels only.

## Hard rules
- Nothing publishes, emails, posts, pushes or spends without Kayam saying yes in this chat. That includes `git push`, changing repo visibility, Vercel deploys, Gmail sends, LinkedIn posts.
- Every number in README, docs or posts must come from a file in `evals/`. Never round up, never mix runs. State the sample size next to each number.
- Tune on the tune half, report the test half. Never tune on the test half.
- No secrets in code, docs or git history. Run a secret scan before any push.
- Keep the Mac cool: run evals with `taskpolicy -b`, one at a time, never two model jobs in parallel.
- Prose that will be posted or submitted goes through the humanizer and clean-user-facing-text skills first.

## Run it
```
source .venv/bin/activate
PYTHONPATH=src LABELLENS_MODELS=fake python -m pytest tests -q     # fast, no models
make api                       # API on :8000 (needs Ollama running with qwen2.5:7b-instruct)
cd web && npm run dev          # UI on :3000
```
Eval commands live in the Makefile and `evals/` (retrieval: `python -m evals.run`; answer level: `evals/tune.py collect` then `report`). Check `make help` or the Makefile before running.

## State as of 2026-12-07
- Latest answer-level run (`evals/report_7b_v2.txt`, 100-question sample, 50 held-out): balanced accuracy 82.5% (70.0% with default thresholds), refused 30/30 unanswerable, citation precision 87.2%, answered 13/20 answerable.
- Retrieval (`evals/results.md`, 300-question golden set): recall@8 86.2% hybrid + rerank vs 78.8% BM25, 82.5% dense.
- Known weak spot: cross-drug comparison (G3) scored 0/5 on the test half. Fan-out retrieval (up to 6 drugs) and the "not mentioned in the sources" fix are built and unit-tested, not yet measured end to end.
- Repo `kayam2x/labellens` was PRIVATE and has uncommitted changes (README, docs, evals). LinkedIn post text is drafted in `docs/LINKEDIN.md` and `linkedin-post.txt`, not posted.
- Tester outreach leads and notes are in the Obsidian vault and the outputs folder. Nothing sent. Send only after Kayam says the go-ahead word.

## Workflow (Kayam's 7 phrases, from the Obsidian note "Build Workflow (7 Phrases)")
1. Launch sub-agents: split work, run in parallel, make them cross-check each other.
2. Write me an implementation spec before code.
3. Interview me when scope is unclear.
4. Verify before you build: get the spec approved.
5. Based on the conversation build me a skill.
6. Automate.
7. Check GitHub first for repos that already solve it.

## Parallel work with git worktrees
One worktree per task so agents never touch the same files:
```
git worktree add ../labellens-wt-<task> -b feat/<task>
```
Each agent works only in its own worktree, runs the tests there, and reports a diff summary. A second agent reviews the first one's diff before anything merges to master. Remove with `git worktree remove ../labellens-wt-<task>` after merging.

## Daily loop
`/today` reads `docs/ROADMAP.md`, does the next unchecked item, and reports. `/review` runs an adversarial review of the current diff.
