# Eval set v2 split declaration

A model drafted `evals/eval_set_v2.jsonl` from read-only access to `labellens.db`. Human review is recorded as `"author": "kayam2x-reviewed"`.

Strict validation passed with zero errors and warnings across 155 rows (65 answerable, 90 unanswerable).

| Split | Rows | Answerable | Unanswerable | SHA-256 of sorted IDs |
|---|---:|---:|---:|---|
| Tune | 62 | 26 | 36 | `76e57ee4108ea799579dcf74f987d43d39aee2fed1a780383888fac245dbcb4e` |
| Test | 93 | 39 | 54 | `b0ce18b8e241c852f546861219e66c22ffa70952f3685ad40ed6cfcc9bb36104` |

Hash UTF-8 IDs joined by LF without a trailing newline. Membership is locked before scoring. The test set is frozen. Exclude it from replay, tuning and inspection. Stop on any hash mismatch.
