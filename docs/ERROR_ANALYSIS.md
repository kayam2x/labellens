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
