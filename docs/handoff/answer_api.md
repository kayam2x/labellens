# Handoff: answer_api (spec 4.4 + API half of 4.5)

## Built
- `src/labellens/answer/`: `chunks.py` (normalizes retrieve() output), `prompt.py` (forced `[n]` citations, `NOT_FOUND` escape), `llm.py` (`OllamaLLM` default, `StubLLM` offline deterministic, `get_llm()`), `verify.py` (per-sentence citation support check), `pipeline.py` (`Answerer`).
- `src/labellens/api/`: `app.py` (FastAPI), `store.py` (read-only SQLite + section diffs), `__main__.py`.

## Python API
```python
from labellens.answer import Answerer, StubLLM
a = Answerer(llm=StubLLM(), retrieve_fn=my_retrieve)   # both optional
a.ask("question", filters={"drug": "warfarin"})        # -> response dict
a.stream("question")   # yields ("token", str)... then ("final", dict)
```
Response: `{answer, citations:[{n, set_id, version, section, span, span_start, span_end, chunk_id}], abstained, latency_ms, tokens:{prompt,completion}}` plus audit fields (G6): `abstain_reason` (`low_retrieval_score|model_not_found|unsupported_citations|null`), `model`, `raw_answer`, `dropped_sentences`, `verification[]`, `retrieved[]`, `disclaimer`. `n` = 1-based index into `retrieved`. `span` = chunk sentence that best supports the cited sentence; offsets are into the chunk text.

## Contract I need from retrieve (retrieval builder)
`labellens.retrieve.retrieve(question, k=8, filters=None) -> list` of dicts or objects with `text, set_id, version, section, score` (also accepts `rerank_score`, `chunk_id`/`id`, and fields nested under `metadata`). If it takes no `k`/`filters`, it's called with only the question. Higher score = better.

## Config (env)
- `LABELLENS_LLM` = `ollama` (default) | `ollama:<model>` | `stub`. `LABELLENS_OLLAMA_MODEL` (default `qwen2.5:7b-instruct`), `OLLAMA_HOST`.
- `LABELLENS_VERIFIER` = `lexical` (default; content-word overlap, and any number in the sentence must appear in the source) | `nli` (needs `sentence-transformers`, ~280MB model). `LABELLENS_SUPPORT_THRESHOLD` (0.6).
- `LABELLENS_MIN_SCORE`: retrieval abstain floor. Unset by default because the score scale depends on the reranker. **Eval builder: tune this on the G5 set.**
- Abstains if more than 50% of sentences are dropped (`max_drop_rate`).
- `LABELLENS_DB` overrides the ingest DB path. `LABELLENS_CORS` (default `*`).

## Endpoints (`python -m labellens.api` or `uvicorn labellens.api:app`)
- `POST /ask` `{question, filters?, stream=true}`. SSE events: `token {text}` (raw model output while generating), then `answer {answer, abstained}` (the verified text; **web should replace the streamed tokens with this**, since unsupported sentences get dropped), `citations [..]`, `done {full response}`; `error {error, detail}` on failure. With `stream:false` or `Accept: application/json`, you get the plain JSON response.
- `GET /label/{set_id}?version=` -> label row + `versions[]` + `sections[]` (each with `tables[]`). 404 if not found, 503 if there's no DB.
- `GET /diff/{set_id}?from=&to=` (defaults to the two latest versions) -> `{set_id, from, to, versions, sections:[{loinc_code, title, status, ops:[{op, from, to}], unified}]}`. Word-level difflib, changed sections only.
- `GET /metrics` -> `{runtime:{queries, abstain_rate, latency_ms_p50, latency_ms_p95}, evals: evals/results.json or null, evals_markdown: evals/results.md or null}`. **Eval builder: write `evals/results.json` if you want structured data on the dashboard.**
- `GET /health`.

## Tests
`python -m pytest -q tests/test_answer.py tests/test_api.py` (15 pass, offline: StubLLM + fake retrieve + ingest fixture DB). I added `tests` to pytest's `pythonpath` in pyproject.toml.

## Open
- I couldn't test against a real Ollama server or the real retrieve() here. Neither was available.
- The G4 diff summary with citations to both versions isn't wired into /ask yet. /diff returns the raw diff only.
