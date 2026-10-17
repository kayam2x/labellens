"""Prompt that forces [n] citations after every factual sentence."""
from __future__ import annotations
from .chunks import Chunk

SYSTEM = (
    "You answer questions about FDA drug labels using ONLY the numbered sources provided.\n"
    "Rules:\n"
    "1. Every factual sentence MUST end with one or more citations like [1] or [2][3], "
    "referring to the source numbers that directly support it.\n"
    "2. Never use outside knowledge. Never cite a source that does not support the sentence.\n"
    "3. If the sources do not contain the answer, reply exactly: NOT_FOUND\n"
    "4. Be concise: at most 6 sentences. No preamble, no medical advice."
)


def format_sources(chunks: list[Chunk]) -> str:
    out = []
    for i, c in enumerate(chunks, 1):
        head = f"[{i}] set_id={c.set_id} version={c.version} section={c.section}"
        out.append(f"{head}\n{c.text.strip()}")
    return "\n\n".join(out)


def build_messages(question: str, chunks: list[Chunk]) -> list[dict]:
    user = f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {question}\nAnswer (with [n] citations):"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
