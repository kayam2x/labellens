# LinkedIn kit

Retrieval numbers are from `evals/results.md` (run generated 2026-10-31, 300-question golden set, 240 answerable). Answer-level numbers are from the 7B run in `evals/report_7b_v2.txt` and `evals/audit_replay.json` (100-question sample, scored on a held-out half of 50: 30 unanswerable, 20 answerable; intervals are 95% percentile bootstrap, 10,000 resamples, seed 20261209, `evals/audit_replay.json`). Recheck both if you rerun evals. Repo link is filled in; swap in a case-study URL if you publish one. Attach `docs/screenshots/chat-1440.png` or the demo video.

## Post draft (~200 words)

I built LabelLens, a question-answering tool over FDA drug labels. Every sentence has to cite the exact label section and version it came from, or the system says "not found."

I picked drug labels because wrong answers cost something. A dosing question or a contraindication has to come from the label itself, so the tool is built around three rules: no claim without a citation, a verifier that drops sentences the cited text doesn't support, and refusal when the label doesn't contain the answer. It also diffs label versions word by word, so you can see what changed in a boxed warning between releases.

What I measured:
- Hybrid search (BM25 + embeddings) with a cross-encoder reranker reached 86% recall@8, against 78.8% for BM25 and 82% for embeddings alone (240 answerable questions).
- With a 7B model, tuning the refusal thresholds on half my questions and testing on the other 50 took balanced accuracy from 70% to 82.5%. It refused all 30 unanswerable questions (28 of 30 with the scope gate off) and its citations were 87% precise (13 answered questions, 95% interval 73% to 100%), but it only answered 13 of 20 answerable ones. Cross-drug comparisons are still the weak spot.
- The sample is small and the golden set is mostly template-generated. I wrote the limits down in the repo next to the results.

Everything runs locally for $0 per query. Not medical advice, a portfolio project.

Repo: https://github.com/kayam2x/labellens

## Résumé bullets

- Built a retrieval-augmented QA system over FDA drug labels and their older versions with sentence-level citations to label section and version, using Python, FastAPI, Qdrant and Next.js.
- Reached 86% recall@8 (vs 78.8% BM25 and 82% dense alone) by combining BM25 and dense retrieval with Reciprocal Rank Fusion and a cross-encoder reranker, and scored 100% recall on the version-change category (G4, 60 questions; plain BM25 also scores 100% there), measured on 240 answerable questions of a 300-question auto-validated golden set.
- Designed citation verification and abstention gates (strict grounding, section-aware refusal, word-level label diffing); with a 7B generator the held-out test split reached 82.5% balanced accuracy (70% with default thresholds), 30 of 30 unanswerable questions refused and 87% citation precision (13 answered questions, 95% interval 73% to 100%) on a 50-question split.
- Made filtered vector search fast (dense p50 153 ms, 240 queries) by replacing local Qdrant's Python-side id scan with exact NumPy cosine over cached embeddings; reranked search runs at 3.1 s p50 (240 queries; int8 cross-encoder); added a CI eval gate that fails on recall or citation-precision regressions.

## Featured section description

LabelLens: ask questions about FDA drug labels and get answers where every sentence cites the label section and version, or an honest "not found." Hybrid retrieval with reranking, a citation verifier, version diffs and a 300-question eval suite, all running on local models. Portfolio project, not medical advice.
