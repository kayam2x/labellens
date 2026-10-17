"""Normalize whatever retrieve() returns into a uniform Chunk."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    text: str
    set_id: str = ""
    version: str = ""
    section: str = ""
    score: float = 0.0
    chunk_id: str = ""
    drug_names: list[str] = field(default_factory=list)


def _get(obj: Any, *names: str, default=None):
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if hasattr(obj, n):
            return getattr(obj, n)
    return default


def to_chunk(obj: Any) -> Chunk:
    if isinstance(obj, Chunk):
        return obj
    meta = _get(obj, "metadata", "meta", default={}) or {}
    def g(*names, default=None):
        v = _get(obj, *names, default=None)
        return v if v is not None else _get(meta, *names, default=default)
    score = g("rerank_score", "score", "rrf_score", default=0.0)
    return Chunk(
        text=str(g("text", "content", "markdown", default="")),
        set_id=str(g("set_id", default="")),
        version=str(g("version", default="")),
        section=str(g("section", "section_title", "loinc_code", default="")),
        score=float(score or 0.0),
        chunk_id=str(g("chunk_id", "id", default="")),
        drug_names=list(g("drug_names", "drugs", default=[]) or []),
    )
