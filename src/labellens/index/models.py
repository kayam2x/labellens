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


# CPU latency knobs (measured on 2 cores, 20 pairs: fp32@256 6.9 s, int8@256 4.0 s, int8@128 2.0 s,
# with recall@8 within noise of fp32@512 x 50 candidates; see docs/handoff/retrieval.md).
RERANK_MAX_LEN = int(os.environ.get("LABELLENS_RERANK_MAXLEN", "128"))
RERANK_INT8 = os.environ.get("LABELLENS_RERANK_INT8", "1") != "0"


def _set_threads() -> None:
    """Use every core for CPU inference (torch defaults can be lower inside containers)."""
    try:
        import torch

        n = int(os.environ.get("LABELLENS_TORCH_THREADS", "0")) or (os.cpu_count() or 1)
        if torch.get_num_threads() != n:
            torch.set_num_threads(n)
    except Exception:  # noqa: BLE001
        pass


class CEReranker:
    """Cross-encoder, loaded once (get_reranker is cached). Pairs are truncated to `max_length`
    tokens (chunk text starts with "<drug> - <section title>:", which carries most of the
    relevance signal), Linear layers are dynamically quantized to int8 (~1.7x on CPU), and all
    pairs are scored in one batch."""

    def __init__(self, model_name: str = RERANK_MODEL, max_length: int = RERANK_MAX_LEN,
                 int8: bool = RERANK_INT8):
        import torch
        from sentence_transformers import CrossEncoder

        _set_threads()
        self.model = CrossEncoder(model_name, device="cpu", max_length=max_length)
        self.model.model.eval()
        self.int8 = False
        if int8:
            try:
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    torch.quantization.quantize_dynamic(self.model.model, {torch.nn.Linear},
                                                        dtype=torch.qint8, inplace=True)
                self.int8 = True
            except Exception as e:  # noqa: BLE001
                log.warning("int8 quantization failed (%s); using fp32 reranker", e)
        self.name = model_name
        self.max_length = max_length

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        import torch

        with torch.inference_mode():
            preds = self.model.predict([(query, t) for t in texts], batch_size=max(1, len(texts)),
                                       show_progress_bar=False)
        return [float(x) for x in preds]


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
