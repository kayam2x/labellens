# Handoff: ingest (spec 4.1)

## Status
Code and tests are done. **The real 500-label subset is NOT loaded yet**: this sandbox's egress proxy blocks api.fda.gov, download.open.fda.gov, dailymed and huggingface (403). Only PyPI is reachable.
`data/labellens.db` exists and has the right schema, but it holds only **3 SYNTHETIC fixture label versions** (`meta.source` = the fixture path). Don't use it for evals.

To load real data, allow `api.fda.gov` (and `download.open.fda.gov` for --full) under claude.ai Settings > Capabilities, then run:
```
PYTHONPATH=src python -m labellens.ingest --subset 500
```
Or run it anywhere with internet and copy `data/labellens.db` over. You can also feed it a downloaded file: `--file drug-label-0001-of-0013.json.zip`.

## CLI
`python -m labellens.ingest --subset N | --full [--source api|bulk|file] [--file PATH] [--db PATH] [--bulk-parts K]`
- With `--subset`, it pages the openFDA API, Rx only (`openfda.product_type:"HUMAN PRESCRIPTION DRUG"`). Set `OPENFDA_API_KEY` for higher rate limits.
- `--full` uses the bulk zips. They are streamed with ijson and each zip is deleted after parsing.
- Safe to re-run: if a (set_id, version) already exists with the same hash, it is skipped. If the hash differs, it counts as `conflict` and the existing row is kept, so stored versions are never overwritten.

## DB contract (`data/labellens.db`)
- `labels(set_id, version, effective_time, brand, generic, rx_otc, hash)` with PK (set_id, version). `hash` is the sha256 of the section content.
- `sections(id, set_id, version, loinc_code, title, text)`. The id is `"{set_id}:{version}:{loinc_code}"`. Each openFDA field becomes one section, mapped to its SPL LOINC code (`src/labellens/ingest/loinc.py`). The title is the canonical LOINC title, not the free-text heading. The text still includes the label's own numbered subsection headings (e.g. "2.2 Renal impairment"), which helps index split subsections.
- `tables(id, section_id, html, rows_json)`. The id is `"{section_id}:t{n}"`. `rows_json` is a list of rows, each a list of cell strings, header row first.
- `meta(key, value)` stores `source` and `ingested_at`.

Key LOINC codes: Boxed Warning 34066-1, Indications 34067-9, Dosage & Admin 34068-7, Contraindications 34070-3, Warnings & Precautions 43685-7, Warnings (old format) 34071-1, Adverse Reactions 34084-4, Drug Interactions 34073-7.

## Python API
`from labellens.ingest import connect, ingest_records, parse_record, DEFAULT_DB`

## Tests
`python -m pytest -q tests/test_ingest.py` (5 pass; offline, uses `tests/fixtures/sample_labels.json`).
Other builders can use that fixture as well. It has 2 versions of `fx-metformin` (for G4 diff testing), plus warfarin and one OTC record that gets filtered out.

## Notes / limits
- openFDA bulk/API holds only the latest version of each set_id. For real version history (G4) you need the DailyMed SPL history API (`/spls/{setid}/history`), which is not built yet. The store already supports multiple versions per set_id.
- Deps added to pyproject.toml: requests, lxml, ijson (dev: pytest).

## Version history from DailyMed (G4, 2026-10-17)
- `python -m labellens.ingest.dailymed --labels 60 --per-label 2` (`make history`). For each picked label it calls `/services/v2/spls/{setid}/history.json`, then downloads older versions as `getFile.cfm?setid=..&type=zip&version=N` (the v2 `/spls/{setid}.xml?version=` endpoint ignores the version and always returns the latest). Rows go through `upsert_label`, so nothing is overwritten and re-runs are idempotent.
- `src/labellens/ingest/spl.py: parse_spl()` parses SPL XML into the same `Label/Section/Table` schema, using the same LOINC map. Text is flattened the openFDA way; checked against 12 live latest-version labels: 273/273 shared sections are byte-identical to the openFDA text. Section *sets* differ slightly (openFDA has some 42229-5/34072-5/34075-5/34074-3 the XML parse lacks; XML has 77290-5/77291-3 openFDA drops), so G4 only diffs sections present in both versions.
- Picker prefers labels whose brand/generic is unique in the DB (ambiguous names make bad G4 questions).
- Current DB: 500 latest + 114 older versions for 60 labels (614 rows). Backup of the pre-history DB is not kept in the repo.
- The index has not been rebuilt with the new versions: run `make index eval`.
