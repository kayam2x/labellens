# Error analysis (7B run, 100-question sample)

Source: `evals/answers_raw_7b_prev.jsonl`, replayed with the tuned gates (support threshold 0, no drop-rate cap, no retrieval-score floor). 60 unanswerable (G5) and 40 answerable (G1-G4, 10 each). Small sample: read the counts, not the percentages.

## Unanswerable questions that got an answer (3 of 60)

| Question | What the model did | Root cause |
|---|---|---|
| "Is dapagliflozin available over the counter in Canada?" | Said no, from general knowledge, citing two unrelated chunks | The corpus is US FDA labels only; nothing checked the question's jurisdiction, and the citation check only tests that a cited chunk supports a sentence, not that the sentence is about Canada |
| "Is sertraline hydrochloride available over the counter in Canada?" | Same | Same |
| "What is the maximum daily dose of Zentrovix?" (not a real drug) | Mapped the name to an unrelated sitagliptin/metformin label and quoted its dose | Retrieval returns something for any query; the verifier confirmed the quote against that label, so every check passed on the wrong drug |

Fix: a scope gate that runs before the model (`src/labellens/answer/scope.py`). It refuses questions naming a non-US place, and questions naming a capitalised drug-like word that is neither in the label set nor in the retrieved text. Replayed on this sample it turns all three into refusals without refusing any answerable question (answer rate unchanged at 77.5% over all 100). Caveats: the gate was written after seeing these failures, so this is not a held-out result; it only catches capitalised names, so a lowercase invented drug would still get through; and the replay cannot see retrieved text, so it is slightly stricter than the live gate.

## Answerable questions that were refused (9 of 40)

- **7 were the model saying NOT_FOUND although retrieval scored the right section highly (0.80-1.00 for six of them).** Five are cross-drug questions (G3, "which of A, B and C mention X"), which matches G3 being the weakest retrieval category (57% recall@8): the three drugs' passages compete for eight slots, and a small model asked to compare across them tends to give up. One is a zoledronic acid renal-dosing question (likely table content) and one is a norethindrone/ethinyl estradiol boxed-warning question.
- **2 were refused by the section rule** ("What are the contraindications for ..." for acetaminophen/codeine and phenobarbital): the right section was retrieved but the model cited a neighbouring one. Fix shipped: regenerate once from the named section only. Not yet re-measured live.

## Where answers are cited but possibly wrong

Citation precision is 76.7% over the 31 answered questions, meaning roughly one in four answers cited a section other than the gold one. Some of those are legitimate (the same fact appears in two sections); the reviewed sample (`evals/review_sample.md`) flags five items where the gold label itself was bad. A fuller hand-check of the answered questions would separate model error from gold-label error.

## What is still open

- G3 comparison answers: retrieve per drug and answer per drug instead of one pooled prompt.
- Tables: chunking now keeps rows and headers together; effect on G2 not yet re-measured.
- Lowercase or misspelled invented drug names are not caught by the scope gate.

## G3 re-run after fan-out and the gap-sentence fix (2026-12-08)

Source: `evals/g3_after_raw.jsonl` (made by `evals/g3_rerun.py`) against the G3 rows of `evals/answers_raw.jsonl`. Same 10 questions, same 7B model, same gates (no score floor, support threshold 0.0, drop cap 0.5).

| | Before | After |
|---|---|---|
| Model said NOT_FOUND (10 questions) | 7 | 2 |
| Test half answered (5 questions) | 0 | 5 |
| Tune half answered (5 questions) | 3 | 3 |
| Citation precision, test half | none answered | 0.57 (5 answered) |
| Citation precision, tune half | 0.37 (3 answered) | 0.57 (3 answered) |

Caveats, all real: n is 5 per half. "Answered" means the system did not abstain, not that the answer is right. The "before" rows come from an earlier code version, so the after run is a different system, not just a replay. G3 was picked because it was the known weak spot, and the test half had been looked at before the fix, so this is not a clean held-out result. With default gates only 1 of 5 test questions is answered. Citation precision of 0.57 is still low. Next: re-run the full 100-question sample with the new code before quoting any overall number.
