# Spec: audit replay numbers (T1)

Goal: every audit number lives in a result file with its sample size, so docs can cite a file instead of a memory.

Source rows: `evals/answers_raw.jsonl` (100 rows, qwen2.5:7b-instruct, bge-small). Split: `tune.split_ids(golden.jsonl)`, test half = 50 questions (30 G5 unanswerable, 20 answerable). No model is loaded; this is a replay of stored rows.

Thresholds: the ones `report_7b_v2.txt` chose on the tune half, `(min_score=None, support=0.0, max_drop_rate=0.5)`. The deployed defaults `(None, 0.6, 0.5)` are replayed alongside for context.

Output: `evals/audit_replay.json`. The script refuses to overwrite an existing file (issue #6).

## Numbers to produce (each with n)

| # | Number | Denominator n |
|---|--------|---------------|
| 1 | Refusals of the unanswerable, scope gate ON (corpus DB) | 30 |
| 2 | Refusals of the unanswerable, scope gate OFF | 30 |
| 3 | Answered of the answerable (scope gate ON) | 20 |
| 4 | Citation precision with 95% bootstrap interval (10,000 resamples, seed 20261209), scope gate ON | answered answerable questions |
| 5 | Kept sentences scoring exactly 0.0 | kept sentences in answered answerable questions |
| 6 | Kept sentences scoring below 0.6 (includes the 0.0 ones) | same |
| 7 | Balanced accuracy and its interval (context) | 50 |

"Kept" = cited and score >= support threshold, as in `tune.replay`.

## Functions used (real signatures)

- `tune.read_rows(path)`, `tune.split_ids(golden, per_cat=10, full=False)`
- `tune.replay(r, min_score, t, mdr)` -> `(abstained, citations)`; the scope gate is `tune._SCOPE["off"]`
- `tune.score(rows, ms, t, mdr)`
- `bootstrap.bootstrap_ci(rows, ids, thresholds, n_resamples, seed)`

## Comparison

Each replayed number is compared with `evals/report_7b_v2.txt` (`test` and `test_defaults`); mismatches are listed in the run output and the report.
