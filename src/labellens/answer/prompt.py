"""Prompt that forces [n] citations after every factual sentence."""
from __future__ import annotations
import re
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


# Cross-drug comparison ("Which of A, B and C ..."): the sources of each drug are labelled and the
# model answers drug by drug. Source numbering and [n] citations are unchanged. A per-drug miss is
# worded without the literal NOT_FOUND, because the pipeline treats that token anywhere in the
# answer as a refusal of the whole question.
MULTI_DRUG = (
    "\n\nThis question compares several drugs. Each source header names its drug (drug=...).\n"
    "- Answer drug by drug, in the order the drugs appear in the question: one sentence per drug, "
    "starting with the drug name, ending with citations [n] to that drug's own sources.\n"
    "- Judge each drug only from its own sources. If a drug's sources do not mention the topic, "
    "write for that drug: \"<drug name>: not mentioned in the sources.\" Do not let one drug's "
    "missing information cause you to skip the other drugs.\n"
    "- Reply exactly NOT_FOUND only if none of the drugs has an answer in the sources.\n"
    "- The six-sentence limit applies per drug."
)
_COMPARE_CUE = re.compile(r"\b(which|compare|comparison|versus|vs\.?|each|both)\b", re.I)


def question_drugs(question: str, chunks: list[Chunk]) -> list[str]:
    """Drugs named in the question, in question order, taken from the retrieved chunks' own
    drug_names (full name or first word of 4+ letters appearing as whole words). No vocabulary
    of its own."""
    ql = question.lower()
    found: dict[str, int] = {}
    for c in chunks:
        for n in c.drug_names:
            for form in (n.lower(), n.split()[0].lower() if len(n.split()[0]) >= 4 else ""):
                m = form and re.search(r"\b" + re.escape(form) + r"\b", ql)
                if m:
                    found.setdefault(n, m.start())
                    break
    return sorted(found, key=found.get)


def _drug_of(c: Chunk, drugs: list[str]) -> str | None:
    return next((d for d in drugs if d in c.drug_names), None)


def is_multi_drug(question: str, chunks: list[Chunk]) -> bool:
    if not _COMPARE_CUE.search(question):
        return False
    drugs = question_drugs(question, chunks)
    return len({_drug_of(c, drugs) for c in chunks} - {None}) >= 2


def format_sources(chunks: list[Chunk], question: str | None = None) -> str:
    drugs = question_drugs(question, chunks) if question and is_multi_drug(question, chunks) else []
    out = []
    for i, c in enumerate(chunks, 1):
        d = _drug_of(c, drugs) if drugs else None
        head = f"[{i}] " + (f"drug={d} " if d else "") + f"set_id={c.set_id} version={c.version} section={c.section}"
        out.append(f"{head}\n{c.text.strip()}")
    return "\n\n".join(out)


def build_messages(question: str, chunks: list[Chunk]) -> list[dict]:
    multi = is_multi_drug(question, chunks)
    user = (f"Sources:\n\n{format_sources(chunks, question if multi else None)}\n\n"
            f"Question: {question}\nAnswer (with [n] citations):")
    return [{"role": "system", "content": SYSTEM + (MULTI_DRUG if multi else "")}, {"role": "user", "content": user}]


def build_repair_messages(messages: list[dict], previous: str) -> list[dict]:
    """One cheap retry: show the model its own answer and restate the format."""
    return messages + [{"role": "assistant", "content": previous}, {"role": "user", "content": REPAIR}]
