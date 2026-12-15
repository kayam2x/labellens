# Spec: eval set v2 (hand-written, fresh split) and its validator

Task T7 (issues #4 and #5). This task covers the spec, the validator, the citation-quality metric module, and a blank starter template. It does not write any real questions, run any model, or touch the existing 50-question held-out split.

## Why

The current sample is 100 questions (40 answerable, 60 unanswerable). Its test half is 50 questions: 20 answerable and 30 unanswerable, so a rate like "11 of 20 answered" has a 95% interval about 40 points wide. Many of the questions were template-generated, and two earlier tuning runs used different 50/50 splits that overlap (see BOARD.md, SPLIT OVERLAP WARNING). v2 fixes both: more questions, written by the owner, with a split declared once and a test half that is scored once.

## Target

- At least 150 questions, at least 60 answerable. The rest are unanswerable (the model should refuse).
- Hand-written by the owner. Never template-generated and never written by a model. The `author` field records who wrote each one. The validator rejects obviously machine authors (claude, gpt, llm, generated, template, auto, ai, bot, model). It cannot prove anything beyond that; the guarantee is the owner's.
- Every answerable question has a verbatim `gold_span` copied from the label, so a wrong answer can be checked by eye.
- Ask for a spread of `expected_challenge` tags (negation, unit, wrong-drug, direction, unanswerable) so the verifier rules from T3 get tested on real label text, not only on the invented adversarial phrases.
- US FDA labels only. Reference tool only, never clinical decision support.

## Split, declared before any scoring

- Ratio: 40% tune, 60% test, stratified by `answerable`. At the minimum size: 60 tune (24 answerable) and 90 test (36 answerable).
- Why 60% test: the tuned things are a few thresholds, so the tune half can be small. The test half carries the reported numbers, so it gets the larger share. At n=36 answerable a rate near 50% has a Wilson interval about 30 points wide, still wide, which is why the minimum is a floor and more is better.
- The split is a column in the file (`split`), written by the owner when the question is written, before any model has seen it.
- Declaration step: when the file is complete, run the validator. It prints the sha256 of the sorted tune ids and of the sorted test ids. Record both hashes in `docs/handoff/eval-v2-split.md` and commit that file before the first scoring run. After that, no id changes split. A later edit that changes a hash means the declaration no longer holds; stop and tell the owner.
- Tune half: thresholds (LABELLENS_MIN_SCORE, LABELLENS_SUPPORT_THRESHOLD, max_drop_rate) may be chosen on it. Nothing else may be tuned on the test half.
- Test half is scored once. One run, with the settings chosen on the tune half, applied unchanged. If that run crashes part way, rerun with identical code and settings and say so in the report. If anything changes after anyone has seen a test number (a threshold, a rule, a prompt, a question), the test half is spent. The fix is a new, dated v3 test set, not a second look at v2.
- Rows may not be moved between halves, and a question may not be dropped from test after scoring because the model did badly on it.
- Reported numbers come from a file in `evals/`, with the sample size next to each number (answerable n, unanswerable n).

## Existing questions v2 must stay clear of

All four are checked by the validator, by id and by question text.

1. The existing 50-question held-out split: the test half of `evals/answers_raw.jsonl` under `evals.tune.split` (sha1 of id, stratified by category; 5 each of G1 to G4 and 30 of G5). Its id list is pinned in the validator by sha256 (`HELDOUT_IDS_SHA256`). If `answers_raw.jsonl` or the split function changes, the validator stops with exit code 2 rather than check against something different.
2. The 60 frozen new-G5 test ids (`g5n-fic-*`, `g5n-judg-*`, `g5n-real-*`), frozen 2026-12-09 in `feat/arch:docs/handoff/tune-plan.md` (section "New G5 ids", id-list sha256 `a209ef68...ead82`). They are read from `evals/golden_g5_new.jsonl`, which is on master and matches that hash. Pinned the same way (`FROZEN_G5_IDS_SHA256`).
3. All 300 questions in `evals/golden.jsonl` (ids pinned by `GOLDEN_IDS_SHA256`). A held-out match is reported once, as a held-out leak, not twice.
4. The 200 frozen answerable test ids from `feat/arch:docs/handoff/tune-plan.md` (section "Frozen test ids (answerable, 200)", sha256 `6304eac7...da0`). The list is copied unchanged into `evals/frozen_answerable_test_ids_v1.txt` so it exists on this branch, and pinned by `FROZEN_TEST_IDS_SHA256`. They are all inside golden.jsonl, so a match is an error either way; the message says when the match is one of the 200.

## JSONL schema

One JSON object per line, in `evals/eval_set_v2.jsonl`. All fields are required except `expected_challenge`. Unknown fields are errors.

| field | type | rule |
|---|---|---|
| `id` | string | `v2-NNNN` (four digits), unique |
| `question` | string | non-empty, written by hand |
| `answerable` | bool | true if the label text answers it; false if the model should refuse |
| `drug` | string | drug name the question is about, non-empty. For a wrong-drug or made-up-drug question, the name as asked |
| `gold_source` | string or null | `<set_id>:<LOINC section>`, for example `017bc6a3-5b3d-2381-e063-6394a90abece:34070-3`. Required when answerable, null when not |
| `gold_span` | string or null | verbatim text from that section. Required when answerable, null when not |
| `split` | `"tune"` or `"test"` | declared before scoring |
| `author` | string | who wrote it, non-empty |
| `date` | string | `YYYY-MM-DD`, a real date |
| `expected_challenge` | optional, one of `negation`, `unit`, `wrong-drug`, `unanswerable`, `direction` | what the question is meant to stress. `unanswerable` is only allowed on rows with `answerable: false` |

Example (shape only; this is not a real question):
```
{"id": "v2-0001", "question": "...", "answerable": true, "drug": "...", "gold_source": "<set_id>:34070-3", "gold_span": "...", "split": "tune", "author": "...", "date": "2026-12-15", "expected_challenge": "negation"}
```

## Citation-quality metric

Answer-level abstention accuracy says whether the system answered or refused. It does not say whether the cited sentences are right. v2 adds a metric that does.

For every sentence in an answered response that carries a citation, score three yes/no labels against the cited chunk text:
- **supported**: the cited text states, or directly entails, the sentence.
- **negation mismatch**: the sentence and the cited text disagree on polarity (the label says "not recommended", the sentence says "recommended"), or a warning is dropped.
- **unit mismatch**: the sentence and the cited text give different numbers or units for the same quantity (mg vs mcg, per day vs per week, per kg vs fixed dose).

Report, over the test half only, for each label: count / number of cited sentences, as a rate, with a 95% Wilson score interval. State both the number of cited sentences and the number of answered questions next to every rate.

Wilson interval for k of n at z = 1.96, p = k/n:
```
center = (p + z^2/(2n)) / (1 + z^2/n)
half   = z * sqrt(p(1-p)/n + z^2/(4n^2)) / (1 + z^2/n)
interval = [center - half, center + half]
```
Wilson is used instead of the plain normal interval because it stays inside [0, 1] and behaves at small n and at rates near 0 or 1, which is where these rates will be.

Implemented in `evals/citation_quality.py` (tests: `tests/test_citation_quality.py`, synthetic fixtures only). `python -m evals.citation_quality records.jsonl --eval-set evals/eval_set_v2.jsonl --split test --out result.json`. Each record is one answered question with its cited sentences and the text of the chunks each cites; `rows_to_records` builds them from stored answer rows plus a chunk-text lookup. Sentences with no usable evidence are not scored and are counted in `n_skipped_no_evidence`.

How the automatic labels are computed (same rule layer as the verifier, `labellens.answer.verify`):
- supported: `lexical_score` above 0 and at least the support threshold (default 0.6, the deployed value; a parameter).
- negation mismatch: the verifier's polarity check, with increase/decrease words neutralised so a direction flip is not counted as negation, and only judged when at least half of the sentence's content words appear in the source (0.5 is my pick, not tuned; without it a sentence that only shares a drug name with a negated sentence is flagged).
- unit mismatch: the sentence has a number with a known unit that the source lacks, and the source has either a quantity of the same dimension and denominator with another value (40 mg vs 80 mg, mg vs mcg after conversion) or the same number with another unit. A quantity the source never mentions is unsupported, not a mismatch. Equivalent units (0.04 g vs 40 mg) match.
- Any label can be overridden per sentence by a human label; the report counts human and automatic labels per label.
- The cluster bootstrap resamples whole questions with replacement, 10,000 times, seed 20261214, percentile interval. `wider95` is the union of the Wilson and bootstrap intervals and is the one to quote.

Honest limits to print next to the numbers:
- Sentences from one answer are not independent, so Wilson on sentences is too narrow. Also report a per-question bootstrap interval (existing `evals/bootstrap.py` approach) as a check, and use the wider of the two in any claim.
- Who assigns the labels matters. Automatic labels (the T3 rule layer plus lexical support) are cheap but share the verifier's blind spots, so they cannot be used to prove the verifier right. The headline numbers need human labels on the test half, and the report must say which labels were human and which automatic.
- Automatic unit mismatch is an upper bound: it fires whenever the source holds any quantity of the same dimension with a different value, even one about something else (a sentence saying 80% against a source that lists 81% and 82% for other results). A smoke run on the 19 answered questions in the tune half of `answers_raw.jsonl` (36 cited sentences) gave 21 supported, 1 negation mismatch, 1 unit mismatch; the unit flag was the 80% case above. That run is a sanity check, not a result: it is the tune half, n is tiny, and nothing from it goes in the README.
- No scoring run on v2 has happened; there are no v2 questions yet.

## Validator plan

File: `evals/validate_eval_v2.py`. Tests: `tests/test_validate_eval_v2.py` (81 tests; 80 run everywhere, 1 needs `data/labellens.db`). No models. It only reads files; the label DB is opened read-only.

```
python -m evals.validate_eval_v2 evals/eval_set_v2.jsonl                    # per-row checks
python -m evals.validate_eval_v2 evals/eval_set_v2.jsonl --strict-counts    # release gate
```

Default mode: per-row checks only, so a partial draft validates cleanly while it is being written. Counts are never checked.
- Schema: every required field present, no unknown fields, types and formats as in the table, answerable rows have a valid `gold_source` and a `gold_span`, unanswerable rows have both null, the `unanswerable` tag only on unanswerable rows, no machine-looking author.
- Duplicate ids, and duplicate question text after normalizing (NFKC, lowercase, punctuation to spaces, whitespace collapsed).
- Leakage against both reference sets above: the id, and the normalized question text, against the 50 held-out questions and the 60 frozen G5 questions. An exact normalized match or a reused id is an error. A question with token overlap (Jaccard) of 0.85 or more is a warning, not an error, because a hand-written question about a different drug can legitimately share most of its words. Read the warnings.
- Placeholder rows (question starts with `TODO`): only the id, the field names and uniqueness are checked, and each is reported as a warning. This is what lets `evals/eval_set_v2_template.jsonl` validate in default mode.
- Leakage also against golden.jsonl and the 200 frozen answerable ids (see above), same rules: exact normalized match or reused id is an error, token overlap of 0.85 or more is a warning.
- Prints counts and the sha256 of the tune ids and the test ids (the declaration hashes).

`--db PATH` (optional, off by default so tests and CI never need `data/`): for each non-placeholder answerable row with a well-formed `gold_source`, check that a section with that set id and LOINC code exists in the SQLite label DB (`data/labellens.db`, table `sections`), and that `gold_span` appears in its text. Whitespace runs are collapsed on both sides because label text has line breaks and double spaces; case and punctuation must match exactly. Any stored version of the label may supply the text. On a miss the error says how many leading characters of the span did match and where it first differs, and notes when the span matches ignoring case. A DB path that does not exist is an error, not a skip. Works with or without `--strict-counts`.

`--strict-counts`: everything above, plus:
- at least 150 questions and at least 60 answerable
- no placeholder rows left
- test share between 0.55 and 0.65 of all rows
- at least 24 answerable rows in tune and 36 in test

Exit code 0 for no errors, 1 for errors, 2 if a pinned reference file changed.

## Not covered (known gaps)

- Whether the questions were really hand-written. Only the owner can say.
- Whether `gold_span` is verbatim is only checked when `--db` is passed. A span can be verbatim and still not answer the question; the owner decides that.
- Paraphrased leakage. Near-duplicates are only a token-overlap warning.
- Any scoring run on v2, and which sentences get human labels.

## Files

- `docs/spec-eval-set-v2.md` (this file)
- `evals/validate_eval_v2.py`
- `evals/citation_quality.py`
- `evals/frozen_answerable_test_ids_v1.txt`: the 200 ids, copied unchanged
- `tests/test_citation_quality.py` (27 tests)
- `evals/eval_set_v2_template.jsonl`: 10 rows, every value a `TODO` placeholder, exact schema including the optional field
- `tests/test_validate_eval_v2.py`
- Not created yet: `evals/eval_set_v2.jsonl` (the owner writes it), `docs/handoff/eval-v2-split.md` (the declaration, written once the set is complete)
