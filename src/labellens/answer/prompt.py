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
    "4. Be concise: at most 6 sentences. No preamble, no medical advice.\n"
    "5. Put citations at the END of each sentence, before the period, as [n] with square "
    "brackets only. Never start a sentence with a citation. Never write (1), [1, 2] or [Source 1].\n"
    "\n"
    "Example of the exact format:\n"
    "Question: What does the label say about use with fluconazole?\n"
    "Answer: Fluconazole may increase warfarin exposure [2]. Monitor INR closely when "
    "starting or stopping fluconazole [2][4].\n"
    "\n"
    "Example when the sources do not answer:\n"
    "Answer: NOT_FOUND"
)

REPAIR = (
    "Your answer did not use the required citation format. Rewrite it using ONLY the sources. "
    "Every sentence must END with its source numbers in square brackets before the period, "
    "like: The maximum dose is 20 mg per day [1][3]. "
    "If the sources do not contain the answer, reply exactly: NOT_FOUND"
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


def build_repair_messages(messages: list[dict], previous: str) -> list[dict]:
    """One cheap retry: show the model its own answer and restate the format."""
    return messages + [{"role": "assistant", "content": previous}, {"role": "user", "content": REPAIR}]
