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

## 2026-10-22: G4 version routing + reranker latency

### What changed
- **Version-aware routing (G4).** When `retrieve()` is called with `filters=None` (the default, as in `evals.run` and the Answerer), `route_query()` parses the question. Change/version questions with a named drug (`is_change` and not a comparison, or two explicit `version N` mentions) get searched with `Filters(drug=..., section=<parsed>, versions=[explicit] | n_latest=2)`. Everything else is unrouted (the parser routed 60/60 G4 and 0/240 other golden items).
- **Pairing.** For a routed query the result is reordered so the top 2 (set_id, section) groups come first as adjacent `(old, new)` pairs. A version missing from the ranked list is filled from the index. The pairs are marked with `scores["pair"] = "old"|"new"` and `scores["pair_with"] = <chunk_id>`. `version_pairs(chunks)` returns `[{set_id, section, old_version, new_version, old, new}]`, which can be fed straight to `diff_versions(db, set_id, old_version, new_version, sections=section)`.
- **New `Filters` fields:** `versions` (an OR-list of exact versions) and `n_latest` (with `latest=True`, keep the newest N per set_id).
- **`parse_query`:** adds `ParsedQuery.versions`, sets `is_change` when two versions are named, caches the drug dictionary on the index, and does a word pre-check before regex matching. It is now cheap per query.
- **`SECTION_ALIASES`:** full SPL titles added (how supplied, medication guide, information for patients, description, indications and usage, dosage and administration, ...). Note that `parse_query(...).sections` now matches more often for other callers too.
- **Drug boost (unrouted queries).** If the query names 1-4 drugs and no filters were passed, drug-filtered BM25 and dense lists are added to the RRF. This raises gold-in-top-20 from 85 to 88% on G1-G3. Turn it off with `LABELLENS_DRUG_BOOST=0`.
- **Reranker speed.** Only the RRF top `RERANK_CANDIDATES` (default 20, env `LABELLENS_RERANK_CANDIDATES`, per-call `rerank_candidates=`) are cross-encoded, and the rest follow in fused order with lower scores. `CEReranker` truncates to 128 tokens (`LABELLENS_RERANK_MAXLEN`), applies int8 dynamic quantization (`LABELLENS_RERANK_INT8=0` turns it off), scores everything as one batch under `inference_mode`, sets torch threads to the CPU count (`LABELLENS_TORCH_THREADS`), and is cached via `get_reranker()`.
- `retrieve(..., auto_route=False)` or any explicit `filters` (even `{}`) gives the old behaviour.

### Measurements (60 answerable golden items, 15 each G1-G4, `random.Random(0)`, existing index, 2 CPU cores)
| config | recall@8 | G1 | G2 | G3 | G4 | p50 | p95 |
|---|---|---|---|---|---|---|---|
| before: hybrid_rerank (50 cand, fp32@512) | 70.3 | 100 | 100 | 64.4 | 16.7 | 28.3 s* | 38.0 s* |
| before: hybrid | 59.2 | 93.3 | 73.3 | 53.3 | 16.7 | 0.46 s | 3.6 s |
| **after: hybrid_rerank (20 cand, int8@128)** | **90.0** | 100 | 100 | 60.0 | 100 | **2.38 s** | 2.98 s |
| after: hybrid_rerank, 24 cand | 91.7 | 100 | 100 | 66.7 | 100 | 2.85 s | 3.12 s |
| after: hybrid | 83.3 | 100 | 80.0 | 53.3 | 100 | 0.32 s | 0.47 s |

*The "before" rerank run shared the CPU with another agent's llama-server, so its latency is inflated about 2x; results.md has 15.1 s p50 uncontended. Reranker-only sweep (45 G1-G3 items, 20 pairs, uncontended): fp32@256 6.9 s, int8@256 4.0 s, int8@192 3.0 s, int8@128 2.0 s. Recall@8 varied 82-89 with no clear trend (G3 swings by ±1 question). fp32@512 with 50 candidates scores 88.1 on the same items.

### Risks / follow-ups
- G4 recall of 100% depends on the template phrasing ("version N ... version M", a named section). Free-form change questions fall back to the newest two versions plus the parsed section. If the parser misses the drug, there is no routing.
- Pairing pins pairs above higher-scored chunks. That is intended for diffs, but the answer prompt then sees old-version text first.
- The 128-token truncation means the reranker sees only the chunk prefix and the first ~90 words. Long sections whose evidence sits deep in the chunk rely on the fused order.
- G3 (multi-drug "which ...") is still the weakest. It needs a class to drug fan-out (`retrieve_compare`), which is out of scope here.
- Memory: the eval process holds about 2.5-3 GB (Qdrant local + models). Concurrent jobs on the 8 GB box got OOM-killed several times.
- The index was not rebuilt and the index code (store/chunking) is unchanged; only `models.py` changed.

## Integration (2026-10-22, integrator)
- Full 240-question run on the rebuilt index: hybrid_rerank 86.7 recall@8 (G1 93.3, G2 96.7, G3 56.7, G4 100), p50 2.1 s / p95 2.4 s. G1/G2/G3 each dropped 3-7 points vs the old 50-candidate fp32 512-token reranker; consider 24 candidates or 192 tokens if latency allows.
