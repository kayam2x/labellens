# LinkedIn kit

Numbers below are from `evals/results.md` (2026-10-22 run); recheck them if you rerun evals. Replace `{link}` before posting. Attach `docs/screenshots/chat-1440.png` or the demo video.

## Post draft (~180 words)

I built LabelLens, a question-answering tool over FDA drug labels where every sentence has to cite the exact label section it came from, or the system says "not found."

I picked drug labels because getting them wrong matters. They're messy XML, the same drug has many versions over the years, and a lot of the important stuff (renal dosing, for example) lives in tables.

A few things I learned:
- Hybrid search (BM25 + embeddings) with a cross-encoder reranker reached 87% recall@8, vs 78% for BM25 alone and 83% for embeddings alone. Routing "what changed between versions" questions to both named label versions took that category from 15% to 100%, though that relies on the question naming the versions.
- My first answer rate looked terrible. Part of it was my citation parser not reading how the model formatted citations; fixing it more than doubled answered questions when I re-checked the stored outputs. The honest part: on a fresh run the small 3B model still says "not found" on most answerable questions, so the next step is a bigger model, not more parsing.
- Abstaining is a feature. It refused 100% of the questions it should refuse (19 of 19 in the latest sample).

Everything runs locally for $0 per query. The evals, limitations and the bugs I hit are all in the repo.

Not medical advice, just a portfolio project. Repo: {link}

## Résumé bullets

- Built a retrieval-augmented QA system over 500 FDA drug labels and 114 older label versions (42k chunks) with sentence-level citations to label section and version, using Python, FastAPI, Qdrant and Next.js.
- Reached 87% recall@8 (vs 78% BM25 and 83% dense alone) by combining BM25 and dense retrieval with Reciprocal Rank Fusion and a cross-encoder reranker, and raised version-change recall from 15% to 100% with version-aware query routing, measured on 240 answerable questions of a 300-question auto-validated golden set.
- Designed citation verification and abstention gates that refused 100% of unanswerable questions; fixed a citation-parsing failure that raised answered questions from 7 to 18 of 40 on replayed model outputs with no unsafe answers added.
- Made filtered vector search usable at 42k vectors (dense p50 271 ms) by replacing local Qdrant's Python-side id scan with exact NumPy cosine over cached embeddings; cut reranked search latency from 15 s to 2.1 s p50 on 2 CPU cores (int8 cross-encoder, 20 candidates); added a CI eval gate that fails on recall or citation-precision regressions.

## Featured section description

LabelLens: ask questions about FDA drug labels and get answers where every sentence cites the label section and version, or an honest "not found." Hybrid retrieval with reranking, a citation verifier, version diffs and a 300-question eval suite, all running on local models. Portfolio project, not medical advice.
