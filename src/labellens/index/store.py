"""Build / load the hybrid index: chunks.jsonl + bm25s + Qdrant (local mode)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import bm25s
import numpy as np

from .chunking import Chunk, chunks_from_db
from .models import get_embedder

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB = os.environ.get("LABELLENS_DB", str(_ROOT / "data" / "labellens.db"))
DEFAULT_INDEX_DIR = os.environ.get("LABELLENS_INDEX_DIR", str(_ROOT / "data" / "index"))
COLLECTION = "chunks"
_W = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return _W.findall(text.lower())


class Index:
    def __init__(self, index_dir: str | Path, chunks: list[Chunk], bm25, qdrant, embedder):
        self.index_dir = Path(index_dir)
        self.chunks = chunks
        self.by_id = {c.chunk_id: i for i, c in enumerate(chunks)}
        self.bm25 = bm25
        self.qdrant = qdrant
        self.embedder = embedder

    # ---- sparse ----
    def bm25_search(self, query: str, mask: np.ndarray | None, n: int) -> list[tuple[int, float]]:
        toks = tokenize(query)
        if not toks or not self.chunks:
            return []
        scores = np.asarray(self.bm25.get_scores(toks), dtype=np.float64)
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if np.isfinite(scores[i]) and scores[i] > 0]

    # ---- dense ----
    def dense_search(self, query: str, mask: np.ndarray | None, n: int) -> list[tuple[int, float]]:
        from qdrant_client import models as qm

        if not self.chunks:
            return []
        qv = self.embedder.encode_query(query).tolist()
        flt = None
        if mask is not None:
            ids = np.nonzero(mask)[0].tolist()
            if not ids:
                return []
            if len(ids) < len(self.chunks):
                flt = qm.Filter(must=[qm.HasIdCondition(has_id=ids)])
        res = self.qdrant.query_points(COLLECTION, query=qv, query_filter=flt, limit=n).points
        return [(int(p.id), float(p.score)) for p in res]


def build_index(db_path: str = DEFAULT_DB, index_dir: str | Path = DEFAULT_INDEX_DIR,
                in_memory: bool = False) -> Index:
    """Chunk every section in the DB and (re)build both indexes. Returns a loaded Index."""
    from qdrant_client import QdrantClient, models as qm

    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks = chunks_from_db(db_path)
    with open(index_dir / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict()) + "\n")

    bm25 = bm25s.BM25()
    bm25.index([tokenize(c.text) for c in chunks] or [[""]], show_progress=False)
    bm25.save(str(index_dir / "bm25"))

    emb = get_embedder()
    qdrant = QdrantClient(location=":memory:") if in_memory else QdrantClient(path=str(index_dir / "qdrant"))
    if qdrant.collection_exists(COLLECTION):
        qdrant.delete_collection(COLLECTION)
    qdrant.create_collection(COLLECTION, vectors_config=qm.VectorParams(size=emb.dim, distance=qm.Distance.COSINE))
    B = 256
    for s in range(0, len(chunks), B):
        part = chunks[s : s + B]
        vecs = emb.encode_docs([c.text for c in part])
        qdrant.upsert(COLLECTION, points=[
            qm.PointStruct(id=s + i, vector=np.asarray(v).tolist(), payload=c.payload())
            for i, (c, v) in enumerate(zip(part, vecs))
        ])
    (index_dir / "meta.json").write_text(json.dumps({"db": str(db_path), "n_chunks": len(chunks),
                                                      "embedder": emb.name, "dim": emb.dim}))
    return Index(index_dir, chunks, bm25, qdrant, emb)


def load_index(index_dir: str | Path = DEFAULT_INDEX_DIR) -> Index:
    from qdrant_client import QdrantClient

    index_dir = Path(index_dir)
    chunks = []
    with open(index_dir / "chunks.jsonl") as f:
        for line in f:
            d = json.loads(line)
            chunks.append(Chunk(**d))
    bm25 = bm25s.BM25.load(str(index_dir / "bm25"))
    emb = get_embedder()
    meta = json.loads((index_dir / "meta.json").read_text())
    if meta.get("embedder") != emb.name:
        raise RuntimeError(f"index built with {meta.get('embedder')} but loaded {emb.name}; rebuild the index")
    return Index(index_dir, chunks, bm25, QdrantClient(path=str(index_dir / "qdrant")), emb)
