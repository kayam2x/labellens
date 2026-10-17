"""Model loading with offline fallbacks.

Real models: BAAI/bge-small-en-v1.5 (dense, 384-d) and BAAI/bge-reranker-base.
If they can't be loaded (no HF access) or LABELLENS_MODELS=fake, deterministic
hashing stand-ins are used so the pipeline and tests still run. Check `.name`
to know which one you got; evals must use the real ones.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
from functools import lru_cache

import numpy as np

log = logging.getLogger(__name__)
DENSE_MODEL = os.environ.get("LABELLENS_DENSE_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("LABELLENS_RERANK_MODEL", "BAAI/bge-reranker-base")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_W = re.compile(r"[a-z0-9]+")


def _fake() -> bool:
    return os.environ.get("LABELLENS_MODELS", "").lower() == "fake"


class HashEmbedder:
    """Feature-hashed bag of words + char trigrams, L2-normalized. Offline stand-in only."""

    name = "hash-embedder"
    dim = 384

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        words = _W.findall(text.lower())
        feats = words + [w[i : i + 3] for w in words for i in range(max(1, len(w) - 2))]
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:4], "little")
            v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class STEmbedder:
    def __init__(self, model_name: str = DENSE_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = model_name
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    def encode_query(self, text: str) -> np.ndarray:
        return self.model.encode([QUERY_PREFIX + text], normalize_embeddings=True)[0]


class OverlapReranker:
    """Offline stand-in: query-term coverage. Real one is a cross-encoder."""

    name = "overlap-reranker"

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(_W.findall(query.lower()))
        out = []
        for t in texts:
            tw = set(_W.findall(t.lower()))
            out.append(len(q & tw) / (len(q) or 1))
        return out


class CEReranker:
    def __init__(self, model_name: str = RERANK_MODEL):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu", max_length=512)
        self.name = model_name

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(x) for x in self.model.predict([(query, t) for t in texts], batch_size=16)]


@lru_cache(maxsize=1)
def get_embedder():
    if not _fake():
        try:
            return STEmbedder()
        except Exception as e:  # noqa: BLE001
            log.warning("dense model unavailable (%s); using HashEmbedder", e)
    return HashEmbedder()


@lru_cache(maxsize=1)
def get_reranker():
    if os.environ.get("LABELLENS_RERANK", "1") == "0":
        return None
    if not _fake():
        try:
            return CEReranker()
        except Exception as e:  # noqa: BLE001
            log.warning("reranker unavailable (%s); using OverlapReranker", e)
    return OverlapReranker()
