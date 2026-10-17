# Handoff: retrieval (spec 4.2 + 4.3)

## Status
The code and tests are done: 13 tests pass, and they run offline. **The real models have not been exercised.** The proxy blocks huggingface.co, so `bge-small-en-v1.5` and `bge-reranker-base` can't download. When they can't load, or when `LABELLENS_MODELS=fake` is set, the code automatically switches to deterministic stand-ins: `HashEmbedder` (384-d feature hashing) and `OverlapReranker` (query-term coverage). Check `index.embedder.name` to see which one is active. Evals must run with the real models. Once HF is allowed, rebuild the index; `load_index` refuses an index that was built with a different embedder.

`data/index/` currently holds a stand-in index over the 3 synthetic ingest labels (18 chunks).

## Build the index
```
PYTHONPATH=src python -m labellens.index --db data/labellens.db --out data/index
```
This writes `chunks.jsonl`, `bm25/` (bm25s), `qdrant/` (Qdrant local mode, collection `chunks`, cosine) and `meta.json`. Qdrant local mode locks its folder, so only **one process** can open `data/index/qdrant` at a time. The API should hold a single `Index` (via `get_index()`, which is cached).

## Public API (`from labellens.retrieve import ...`)
- `retrieve(query, filters=None, k=8, *, mode="hybrid_rerank", index=None, candidates=50) -> list[Chunk]`
  - `mode`: `bm25` | `dense` | `hybrid` (RRF, k=60) | `hybrid_rerank`. These four are the eval baselines.
  - Each result is a copy of a `Chunk` with `score` (the final score) and `scores` = {bm25, bm25_rank, dense, dense_rank, rrf, rerank}. This feeds the G6 audit trail.
- `Filters(drug, section, set_id, version, as_of, latest=True, kind)`. A plain dict is also accepted. Values inside one list are OR-ed; separate fields are AND-ed.
  - `drug`: case-insensitive match against brand and generic names.
  - `section`: a LOINC code or an alias from `SECTION_ALIASES` (e.g. "warnings" maps to 43685-7 + 34071-1).
  - **By default only the latest version of each set_id is searched.** Use `version="1"` for an exact version, or `as_of="YYYYMMDD"` for the newest version effective on that date.
  - `kind`: `text` | `table`.
- `retrieve_compare(query, drugs, filters=None, k_per_drug=3) -> {drug: [Chunk]}` runs the G3 fan-out. `merge_compare(groups)` then interleaves the per-drug results round-robin.
- `diff_versions(db_path, set_id, old_version=None, new_version=None, sections=None, include_unchanged=False) -> [SectionDiff]` gives G4 sentence-level diffs per LOINC section. It defaults to the previous version vs the latest. Each `SectionDiff` carries status, added/removed sentences, a unified diff, and `old_section_id`/`new_section_id` for citing both versions. `list_versions(db, set_id)` lists a label's versions.
- `parse_query(q, index) -> ParsedQuery(drugs, sections, is_comparison, is_change, year)`. Drug names are matched against a dictionary built from the index (RxNorm-lite). Answer/API can use this to choose filters, fan-out, or a diff.

## Chunk fields (`labellens.index.Chunk`)
`chunk_id, set_id, version, effective_time, section (LOINC), section_title, subsection ("5.1"|None), drug_names, text, kind, section_id (= sections.id from ingest), rows (tables only, raw rows_json), table_id, score, scores`.
- Text is prefixed with `"<drug names> - <section title>: "`.
- Chunks are cut at numbered subsection headings, then windowed to at most 512 tokens with 64 of overlap. The window uses a 0.75× whitespace-token budget as headroom for WordPiece.
- Table chunks put markdown in `text` and the exact cells in `rows`.

## Tests
`python -m pytest -q tests/test_retrieve.py` runs on the fixture `tests/fixtures/retrieval_labels.json` (2 statins, warfarin, and metformin v1/v2 with an eGFR table). Set `LABELLENS_MODELS=real` to test with the real models.

## Notes
- Deps added to pyproject: bm25s, qdrant-client, sentence-transformers, numpy. torch came from PyPI because the CPU index was blocked.
- The local Python is 3.13; the spec says 3.11. The code is compatible with both.
- BM25 filtering masks the full score vector, and dense filtering uses a Qdrant `HasIdCondition`. Both are fine at 500 labels. At ~15k labels, switch dense filtering to payload filters (`drug_names_lc`, `section`, `version` are stored in the payload).
