"""Fetch openFDA drug label records: API paging, bulk zip (streamed), or local file."""
from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path
from typing import Iterator

import requests

API = "https://api.fda.gov/drug/label.json"
BULK_INDEX = "https://api.fda.gov/download.json"
RX_QUERY = 'openfda.product_type:"HUMAN PRESCRIPTION DRUG"'


def iter_api(limit: int, page: int = 100, api_key: str | None = None) -> Iterator[dict]:
    """Page the openFDA API (max skip 25000; fine for a dev subset)."""
    api_key = api_key or os.environ.get("OPENFDA_API_KEY")
    got = 0
    while got < limit:
        params = {"search": RX_QUERY, "limit": min(page, limit - got), "skip": got}
        if api_key:
            params["api_key"] = api_key
        for attempt in range(4):
            r = requests.get(API, params=params, timeout=60)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            break
        results = r.json().get("results", [])
        if not results:
            return
        for rec in results:
            yield rec
        got += len(results)
        time.sleep(0.3)  # stay under 240 req/min unauthenticated


def bulk_part_urls() -> list[str]:
    idx = requests.get(BULK_INDEX, timeout=60).json()
    return [p["file"] for p in idx["results"]["drug"]["label"]["partitions"]]


def iter_bulk(raw_dir: Path, parts: int = 1, keep_zip: bool = False) -> Iterator[dict]:
    """Download bulk zip parts and stream records with ijson (no full load in RAM)."""
    import ijson

    raw_dir.mkdir(parents=True, exist_ok=True)
    for url in bulk_part_urls()[:parts]:
        dest = raw_dir / url.rsplit("/", 1)[-1]
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        try:
            with zipfile.ZipFile(dest) as z:
                name = z.namelist()[0]
                with z.open(name) as fh:
                    yield from ijson.items(fh, "results.item")
        finally:
            if not keep_zip:
                dest.unlink(missing_ok=True)


def iter_file(path: Path) -> Iterator[dict]:
    """Local openFDA-shaped file: {'results': [...]}, a JSON list, JSONL, or a .zip of those."""
    path = Path(path)
    if path.suffix == ".zip":
        import ijson

        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as fh:
            yield from ijson.items(fh, "results.item")
        return
    text = path.read_text()
    if path.suffix == ".jsonl":
        for line in text.splitlines():
            if line.strip():
                yield json.loads(line)
        return
    data = json.loads(text)
    yield from (data["results"] if isinstance(data, dict) else data)
