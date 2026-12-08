Read CLAUDE.md and docs/ROADMAP.md. Find the first unchecked item for the current day.

1. Say in two lines what "done" looks like for it.
2. If the item has independent parts, launch parallel sub-agents, one git worktree each (see CLAUDE.md). Give each a one-sentence job, the rules (do not touch master, do not publish, no invented numbers) and what to report.
3. Have a separate agent cross-check each result against the files in evals/ and run the fast tests.
4. Merge only what passed. Tick the item in docs/ROADMAP.md and add one line to the Log at the bottom.
5. Report in five lines or fewer: what changed, the numbers (with sample sizes), what is still open, and anything that needs Kayam's yes.

Do not push, post, email or spend. Stop and ask when you reach one of those.
