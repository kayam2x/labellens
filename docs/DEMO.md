# 60-second demo script

Record at 1440 px wide, browser zoom 110%, with the API running against the real index (`LABELLENS_MODELS=real LABELLENS_LLM=ollama:qwen2.5:3b make demo`). Answers take over a minute on CPU, so record each answer in full and cut out the wait in editing (put a small "sped up" label on screen). Pick questions you've already checked give clean answers.

| Time | Shot | On screen | Voiceover |
|---|---|---|---|
| 0:00-0:05 | Title card | "LabelLens: cited answers from FDA drug labels" | "This is LabelLens. It answers questions about FDA drug labels, and it has to show its sources." |
| 0:05-0:18 | Chat view, type a G1 question (e.g. a warfarin interaction) | Answer streams in, `[1]` `[2]` markers appear | "I ask a question. Every sentence in the answer cites a specific label section." |
| 0:18-0:26 | Click a citation | Cited span highlighted in the source panel, with section and version | "Click a citation and you see the exact text it came from, and which version of the label." |
| 0:26-0:33 | Cut to a terminal: `curl -s localhost:8000/ask -d '{"question":"...","stream":false}' -H "Content-Type: application/json" \| jq '.retrieved[0].scores, .verification[0]'` | Per-chunk BM25, dense, RRF and rerank scores, plus the verifier result (the UI has no scores panel yet) | "Every answer keeps its audit trail: what was retrieved and how each piece scored." |
| 0:33-0:41 | Ask a question that should be refused (boxed warning on a drug with none, or a fake drug) | Abstention card with the reason | "If the labels don't support an answer, it says so instead of guessing." |
| 0:41-0:49 | Diff view for a label with two versions | Added and removed sentences highlighted | "Labels change over time. Every version is stored, so you can see what changed." |
| 0:49-0:56 | Metrics dashboard | Baseline table, rerank row highlighted | "I evaluated it on 300 questions. Reranking took recall from {X} to {X} percent, and the evals ship with the repo." |
| 0:56-1:00 | End card | Repo link, "Not medical advice" | "All local models, zero cost per query. Link's in the description." |

## Shot checklist

- [ ] Clear browser history and autocomplete, hide bookmarks bar
- [ ] Warm up Ollama and the reranker with one throwaway question
- [ ] Record the mobile view (390 px) for a 3-second cutaway, optional
- [ ] Captions burned in (most LinkedIn video plays muted)
- [ ] Keep the "Not medical advice" disclaimer visible in the first and last shot
- [ ] Export 1080p, under 60 s, MP4
