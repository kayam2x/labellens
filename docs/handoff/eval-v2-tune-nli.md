# Eval set v2 hybrid NLI replay

The [replay report](../../evals/replay_v2_tune_nli.json) covers 62 tune rows with `n_test_rows_touched=0`. The hybrid verifier used `cross-encoder/nli-deberta-v3-xsmall` with frozen thresholds of 0.5 for `NEG_MIN_OVERLAP` and 0.6 for support.

| Tune metric | Result |
|---|---|
| Answerable questions answered | 14/26 |
| Unanswerable questions refused | 36/36 (100%) |
| Gold-section precision | 11/21 distinct sections, counted separately per answer |
| Latency across 62 rows | 16.69 s median, 23.40 s P95 |

## Failure buckets

Of the 26 answerable questions, the system refused 9 for unsupported citations and 3 because the model returned “not found.” Of the 14 answers returned, 3 omitted the gold section and 5 cited additional non-gold sections.

## Provenance

- Code evaluated (merge) — `4cfd7d16a47e40b21d0f3096f7f3d25d5ed07a31`
- Report committed — `9d33a8ad1d4ac3438201e5db7eee3b46f4bc30b0`

## Next step (paused until pharmacist feedback)

Both tasks require pharmacist feedback and explicit owner approval before work resumes.

- Issue #2 — Reduce the 9 unsupported-citation refusals among 26 answerable questions while preserving the 100% refusal rate on unanswerable questions (36/36).
- Issue #5 — Score the [frozen 93-row test split](eval-v2-split.md). Keep it sealed until authorized.
