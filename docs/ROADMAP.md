# LabelLens roadmap: 8 days to a project that stands out

Rule: one block per day, about 90 minutes of Kayam's time at most. Claude Code does the rest with `/today`. Tick items off. Anything that publishes, emails or spends needs Kayam's yes.

## Why this beats a typical healthcare-RAG post
Most posts in this space say "we use RAG and we know when not to answer" with no numbers and no repo. LabelLens can show: a public repo, a 300-question eval, a held-out test split, a failure table, and the cases where it refuses. Every day below adds one more piece of evidence, not one more feature.

## Day 0: ship what exists (Kayam, 40 min)
- [x] Run the tests, commit everything, secret-scan the history
- [x] Make the repo public (done 2026-12-08)
- [ ] Record the 60-second demo (travoprost dose, memantine renal, buspirone contraindications, fake drug refusal)
- [ ] Post `linkedin-post.txt` with the video (Kayam posts)

## Day 1: fix the visible weakness
- [x] Re-run the cross-drug (G3) questions end to end with fan-out and the gap-sentence fix. Report before/after with n.
- [x] If G3 improves, add it to docs/ERROR_ANALYSIS.md. If not, write down why.

## Day 2: make the numbers harder to doubt
- [ ] Run the full 300 with the 7B model overnight at background priority
- [ ] Add bootstrap confidence intervals to the report
- [ ] Hand-check 30 answers; record how often the verifier and a human disagree

## Day 3: borrow one idea from the research
The Pareto paper (arXiv 2409.15127) frames results as cost vs accuracy. Do that for LabelLens.
- [ ] Plot answer accuracy vs latency vs cost for 3B local, 7B local, and optionally one hosted model on a small sample (hosted calls cost money: ask first)
- [ ] Add the plot to the README and the /metrics page

## Day 4: let people try it without installing anything
- [ ] Static case-study page: 10 recorded answers with citations, 3 refusals, the version diff. No live model.
- [ ] Deploy free on Vercel (Kayam approves)

## Day 5: real feedback
- [ ] Three-question Tally form
- [ ] Send the tester emails from the Obsidian/outputs outreach file when Kayam says the go-ahead word
- [ ] Log replies in this file

## Day 6: act on feedback and show the MCP server
- [ ] Fix the top 3 things testers hit
- [ ] Record a 30-second clip of `labellens-mcp` answering a question inside Claude Desktop (see docs/MCP.md)

## Day 7: write-up
- [ ] Follow-up post: what testers said, what changed, before/after numbers
- [ ] Update résumé bullets and the GitHub README top section

## Log
- 2026-12-07: roadmap created. Repo still private, changes uncommitted, post not published.
- 2026-12-08: Day 1 done. G3 re-run (10 questions, 7B): model NOT_FOUND 7/10 -> 2/10; test half answered 0/5 -> 5/5, tune half 3/5 -> 3/5. Not a clean held-out result (see ERROR_ANALYSIS). Data: evals/g3_after_raw.jsonl. Pushed b6fa4fe (scan clean).
- 2026-12-08: Day 0 partly done: tests, commit, secret scan, repo public, LICENSE, topics done. Demo video and LinkedIn post still open (Kayam).
