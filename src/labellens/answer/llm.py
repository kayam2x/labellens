"""Pluggable LLM clients. Ollama is the default; StubLLM is offline and deterministic."""
from __future__ import annotations
import json
import os
import re
from typing import Iterator, Protocol

from .chunks import Chunk


class LLMClient(Protocol):
    name: str
    def stream(self, messages: list[dict], chunks: list[Chunk]) -> Iterator[str]: ...


class OllamaLLM:
    """Streams from a local Ollama server (/api/chat)."""
    def __init__(self, model: str | None = None, host: str | None = None, timeout: float | None = None):
        self.model = model or os.getenv("LABELLENS_OLLAMA_MODEL", "qwen2.5:7b-instruct")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        # read timeout covers prompt evaluation before the first token: ~3k prompt tokens on a
        # 2-core CPU can take >120 s, so the default is 300 s (LABELLENS_LLM_TIMEOUT)
        self.timeout = timeout or float(os.getenv("LABELLENS_LLM_TIMEOUT", "300"))
        self.name = f"ollama:{self.model}"
        self.last_usage: dict = {}
        # hard cap on generated tokens: without it a degenerate repetition loop runs forever
        # (Ollama's context shift keeps it going and the streaming read timeout never fires)
        self.max_tokens = int(os.getenv("LABELLENS_MAX_TOKENS", "512"))

    def _options(self) -> dict:
        return {"temperature": 0, "num_predict": self.max_tokens}

    def stream(self, messages, chunks):
        import requests
        r = requests.post(f"{self.host}/api/chat", stream=True, timeout=self.timeout,
                          json={"model": self.model, "messages": messages, "stream": True,
                                "keep_alive": os.getenv("LABELLENS_KEEP_ALIVE", "30m"),
                                "options": self._options()})
        r.raise_for_status()
        import time as _t
        deadline = _t.monotonic() + float(os.getenv("LABELLENS_LLM_DEADLINE", "600"))
        for line in r.iter_lines():
            if _t.monotonic() > deadline:   # wall-clock cap per generation
                r.close()
                self.last_usage = {"prompt": 0, "completion": 0}
                return
            if not line:
                continue
            d = json.loads(line)
            piece = d.get("message", {}).get("content", "")
            if piece:
                yield piece
            if d.get("done"):
                self.last_usage = {"prompt": d.get("prompt_eval_count", 0),
                                   "completion": d.get("eval_count", 0)}


_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9]+")


class StubLLM:
    """Deterministic offline 'LLM': picks the sentence from each top chunk that best
    overlaps the question and cites it. Lets tests and demos run without a model."""
    name = "stub"

    def __init__(self, max_sentences: int = 3, min_overlap: int = 1):
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap
        self.last_usage: dict = {}

    def stream(self, messages, chunks):
        question = messages[-1]["content"].rsplit("Question:", 1)[-1]
        qwords = {w for w in _WORD.findall(question.lower()) if len(w) > 3}
        picked = []
        for i, c in enumerate(chunks, 1):
            best, best_n = None, 0
            for s in _SENT.split(c.text.strip()):
                n = len(qwords & set(_WORD.findall(s.lower())))
                if n > best_n:
                    best, best_n = s.strip(), n
            if best and best_n >= self.min_overlap:
                picked.append((best_n, i, best.rstrip(".") + "."))
        picked.sort(key=lambda t: (-t[0], t[1]))
        if not picked:
            text = "NOT_FOUND"
        else:
            text = " ".join(f"{s[:-1]} [{i}]." for _, i, s in picked[: self.max_sentences])
        self.last_usage = {"prompt": sum(len(m["content"].split()) for m in messages),
                           "completion": len(text.split())}
        for tok in re.findall(r"\S+\s*", text):
            yield tok


def get_llm(name: str | None = None) -> LLMClient:
    name = (name or os.getenv("LABELLENS_LLM", "ollama")).lower()
    if name == "stub":
        return StubLLM()
    if name.startswith("ollama"):
        model = name.split(":", 1)[1] if ":" in name else None
        return OllamaLLM(model=model)
    raise ValueError(f"unknown LLM backend: {name}")
