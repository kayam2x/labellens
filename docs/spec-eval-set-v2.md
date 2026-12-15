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

All five are checked by the validator, by id and by question text. Each source file is also pinned by its file-byte sha256 (not only its ids), so editing a question's wording in place, or rewriting the file with a rerun, stops the validator with exit code 2 instead of silently weakening the check: `RAW_FILE_SHA256` (answers_raw.jsonl), `G5_FILE_SHA256` (golden_g5_new.jsonl, the same `90497a2f...` recorded in the tune plan), `GOLDEN_FILE_SHA256` (golden.jsonl), `ADVERSARIAL_FILE_SHA256` (adversarial_raw.jsonl). If you legitimately rerun `evals/tune.py collect` or `evals/adversarial.py`, those files change and the pins must be re-reviewed by the owner.

1. The existing 50-question held-out split: the test half of `evals/answers_raw.jsonl` under `evals.tune.split` (sha1 of id, stratified by category; 5 each of G1 to G4 and 30 of G5). Its id list is pinned in the validator by sha256 (`HELDOUT_IDS_SHA256`). If `answers_raw.jsonl` or the split function changes, the validator stops with exit code 2 rather than check against something different.
2. The 60 frozen new-G5 test ids (`g5n-fic-*`, `g5n-judg-*`, `g5n-real-*`), frozen 2026-12-09 in `feat/arch:docs/handoff/tune-plan.md` (section "New G5 ids", id-list sha256 `a209ef68...ead82`). They are read from `evals/golden_g5_new.jsonl`, which is on master and matches that hash. Pinned the same way (`FROZEN_G5_IDS_SHA256`).
3. All 300 questions in `evals/golden.jsonl` (ids pinned by `GOLDEN_IDS_SHA256`). A held-out match is reported once, as a held-out leak, not twice.
4. The 200 frozen answerable test ids from `feat/arch:docs/handoff/tune-plan.md` (section "Frozen test ids (answerable, 200)", sha256 `6304eac7...da0`). The list is copied unchanged into `evals/frozen_answerable_test_ids_v1.txt` so it exists on this branch, and pinned by `FROZEN_TEST_IDS_SHA256`. They are all inside golden.jsonl but are checked directly, with their own codes (`leak-frozen-id`, `leak-frozen-text`).
5. The 15 prompts in `evals/adversarial_raw.jsonl` (key `q`; the file has no ids, so they are numbered `adv-01` to `adv-15` in file order). Membership pinned by the sha256 of the sorted prompts (`ADVERSARIAL_QUESTIONS_SHA256`). The verifier rules were designed against these, so a v2 question that repeats one would test what the rules were built for.

Ids are compared in normalized form (case, `-` vs `_` vs spaces, zero padding): `G1_0001`, ` g1-1 ` and `g1-0001` are the same id. The id check runs whether or not the row's own id passes the `v2-NNNN` format check, so a copied id is reported as a leak as well as a bad id.

### gold_source is the real leakage defense

The golden questions are templated and concentrated: the 200 frozen test ids cover 107 label sets and 208 (label, section) pairs, and four LOINC sections hold most of them. A v2 question about the same label section as a golden question is leakage in spirit however it is worded. So the validator also compares each row's `gold_source` (`<set_id>:<section>`) with the `gold` entries of every golden question (`leak-gold-source`, an error) and says whether the match is a frozen test id or a held-out question. Pick a label or a section that golden does not use. If `gold_source` is not filled in yet but `gold_span` is, a span of 8 or more words that contains, or is contained in, a golden `answer_hint` is also an error (`leak-gold-span`).

The question-text check is weaker on purpose and should be read that way. The 0.85 token-overlap cutoff (Jaccard on the set of words) is kept, and it catches copy-paste and light edits only. Probes against a real frozen question: the same question with its words reversed scores 1.0, an extended rewording scores 0.73, a rewording of the same ask scores 0.27, and only 3 pairs inside golden.jsonl reach 0.85. Paraphrases pass the text check. Section matching above is what stops them.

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

Implemented in `evals/citation_quality.py` (tests: `tests/test_citation_quality.py`, synthetic fixtures only). `python -m evals.citation_quality records.jsonl --eval-set evals/eval_set_v2.jsonl --split test --out result.json`. Each record is one answered question with its cited sentences and the text of the chunks each cites; `rows_to_records` builds them from stored answer rows plus a chunk-text lookup. Nothing is silently dropped: see the buckets below.

How the automatic labels are computed (same rule layer as the verifier, `labellens.answer.verify`):
- supported: `lexical_score` above 0 and at least the support threshold (default 0.6, the deployed value; a parameter).
- negation mismatch: the verifier's polarity check, with increase/decrease words neutralised so a direction flip is not counted as negation, and only judged when at least half of the sentence's content words appear in the source (0.5 is my pick, not tuned; without it a sentence that only shares a drug name with a negated sentence is flagged).
- unit mismatch: the sentence has a number with a known unit that the source lacks, and the source has either a quantity of the same dimension and denominator with another value (40 mg vs 80 mg, mg vs mcg after conversion) or the same number with another unit. A quantity the source never mentions is unsupported, not a mismatch. Equivalent units (0.04 g vs 40 mg) match.
- Any label can be overridden per sentence by a human label; the report counts human and automatic labels per label.
- The cluster bootstrap resamples whole questions with replacement, 10,000 times, seed 20261214, percentile interval. `wider95` is the union of the Wilson and bootstrap intervals and is the one to quote.

Every claim sentence of an answer lands in exactly one bucket, and each bucket is reported next to the intervals:
- scored: it has evidence text and gets the three labels (the cited-only view, `labels`).
- `n_uncited_sentences`: the model gave no citation.
- `n_dangling_only_sentences`: it cited only sources that were not retrieved. `verify()` stores these as `cited=[]`, so they look uncited in stored rows; `rows_to_records` re-parses `raw_answer` with `verify.parse_answer` to tell them apart.
- `n_skipped_no_evidence`: it cites a retrieved source whose text is blank or missing from the lookup. This is a data error, not a result, so `--split test` exits 1 and writes no numbers while it is above 0. Other splits report it.
Also reported: `n_dangling_citations` (every out-of-range reference, including inside scored sentences) and `n_sentences_with_dangling`; `n_sources_narrowed` and `n_sentences_narrowed` (sources the verifier removed from a supported sentence, so the stored `cited` shows only the sources that passed); `n_gap_statements` (honest "not mentioned in the sources" lines, which the verifier does not treat as claims); `n_claim_sentences` (all buckets); `n_records_without_raw_answer` (rows where dangling citations cannot be seen).
Evidence for a scored sentence is the text of all its valid citations as the model wrote them, not the narrowed set, so the verifier's own filtering does not flatter the support rate.

`all_claims.supported` is the headline support rate: k supported over all claim sentences, counting uncited, dangling-only and blank-evidence sentences as unsupported, with the same Wilson and cluster-bootstrap intervals. Quote it next to the cited-only rate; the cited-only rate alone drops the sentences most likely to be wrong. The mismatch labels have no all-claims view because text that is not there cannot disagree with its source and a bigger denominator would only flatter them.

### Frozen: NEG_MIN_OVERLAP = 0.5

`NEG_MIN_OVERLAP = 0.5` in `evals/citation_quality.py` is frozen as of 2026-12-15, before any v2 test question exists or has been scored. A sentence is only judged for negation mismatch when at least half of its content words appear in its cited text. The value was picked, not tuned. A test in `tests/test_citation_quality.py` pins it in code and checks this paragraph exists, and the report prints it under `settings.negation_min_overlap`. Changing it after anyone has seen a test number voids the test half under the rule above. If the owner wants a different value, change it and commit before the first scoring run and say why here.
The gate can only remove negation flags, never add them, so it can only make the system look better. For that reason the report always shows `n_polarity_not_judged` (also inside `labels.negation_mismatch`): the sentences for which the gate meant polarity was not compared (not counting sentences a human labelled). On the 36 scored tune sentences in the smoke run below, 9 were under the gate. Read the negation rate together with that count.

Honest limits to print next to the numbers:
- Sentences from one answer are not independent, so Wilson on sentences is too narrow. Also report a per-question bootstrap interval (existing `evals/bootstrap.py` approach) as a check, and use the wider of the two in any claim.
- Who assigns the labels matters. Automatic labels (the T3 rule layer plus lexical support) are cheap but share the verifier's blind spots, so they cannot be used to prove the verifier right. The headline numbers need human labels on the test half, and the report must say which labels were human and which automatic.
- Automatic unit mismatch is an upper bound: it fires whenever the source holds any quantity of the same dimension with a different value, even one about something else (a sentence saying 80% against a source that lists 81% and 82% for other results). A smoke run on the 19 answered questions in the tune half of `answers_raw.jsonl` (the first version of this metric) scored 36 cited sentences: 21 supported, 1 negation mismatch, 1 unit mismatch. It had silently dropped 7 uncited sentences; counting them, 21 of 43 claim sentences are supported (about 49%, not 58%). The tune half had 0 dangling references and 0 narrowed sources, so those two counters were not exercised on real rows. The unit flag was the 80% case above. That run is a sanity check, not a result: it is the tune half, n is tiny, and nothing from it goes in the README.
- No scoring run on v2 has happened; there are no v2 questions yet.

## Validator plan

File: `evals/validate_eval_v2.py`. Tests: `tests/test_validate_eval_v2.py` (112 tests; 111 run everywhere, 1 needs `data/labellens.db`). No models. It only reads files; the label DB is opened read-only.

```
python -m evals.validate_eval_v2 evals/eval_set_v2.jsonl                    # per-row checks
python -m evals.validate_eval_v2 evals/eval_set_v2.jsonl --strict-counts    # release gate
```

Default mode: per-row checks only, so a partial draft validates cleanly while it is being written. Counts are never checked.
- Schema: every required field present, no unknown fields, types and formats as in the table, answerable rows have a valid `gold_source` and a `gold_span`, unanswerable rows have both null, the `unanswerable` tag only on unanswerable rows, no machine-looking author.
- Duplicate ids, and duplicate question text after normalizing (NFKC, lowercase, punctuation to spaces, whitespace collapsed).
- Leakage against both reference sets above: the id, and the normalized question text, against the 50 held-out questions and the 60 frozen G5 questions. An exact normalized match or a reused id is an error. A question with token overlap (Jaccard) of 0.85 or more is a warning, not an error, because a hand-written question about a different drug can legitimately share most of its words. Read the warnings.
- Placeholder rows (question starts with `TODO`): the schema checks are limited to the id, the field names and uniqueness, and each row is reported as a warning. This is what lets `evals/eval_set_v2_template.jsonl` validate in default mode. A TODO prefix does not switch the leakage checks off: the id, the question text with the prefix removed, a filled-in `gold_source` and a filled-in `gold_span` are all still checked against the references.
- Leakage against all five reference sets (see above), by normalized id and by normalized question text: an exact match or a reused id is an error, token overlap of 0.85 or more is a warning. Plus `gold_source` and `gold_span` leakage against golden.
- Cross-row near-duplicates inside v2: any two real rows with token overlap of 0.85 or more get a warning (`near-duplicate-v2`); if one is in tune and the other in test the code is `near-duplicate-v2-cross-split`, because tuning could then see a test question. Placeholder rows are not compared with each other.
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
- Paraphrased leakage in the question text (see the 0.85 note above). A paraphrase of a golden question about a different label section passes, and that is fine; one about the same section is caught by `gold_source`. A paraphrase with `gold_source` left blank until later is only caught if its span is long enough to match an `answer_hint`.
- Reference text for the check is pinned by file bytes, but the frozen-200 id list file (`frozen_answerable_test_ids_v1.txt`) is pinned by ids only.
- Any scoring run on v2, and which sentences get human labels.

## Files

- `docs/spec-eval-set-v2.md` (this file)
- `evals/validate_eval_v2.py`
- `evals/citation_quality.py`
- `evals/frozen_answerable_test_ids_v1.txt`: the 200 ids, copied unchanged
- `tests/test_citation_quality.py` (40 tests)
- `evals/eval_set_v2_template.jsonl`: 10 rows, every value a `TODO` placeholder, exact schema including the optional field
- `tests/test_validate_eval_v2.py`
- Not created yet: `evals/eval_set_v2.jsonl` (the owner writes it), `docs/handoff/eval-v2-split.md` (the declaration, written once the set is complete)
