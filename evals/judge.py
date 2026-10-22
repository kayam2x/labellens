"""LLM-judge faithfulness (Ragas-style, claim level), run locally through Ollama.

For each answered question:
  1. the judge splits the answer into atomic claims (citation markers stripped);
  2. the judge marks each claim SUPPORTED / NOT_SUPPORTED against only the chunks the answer cited;
  faithfulness = supported claims / claims.  The run score is the mean over answered questions.

Opt-in: `python -m evals.run --judge [ollama:qwen2.5:3b]`. Default model qwen2.5:3b, temperature 0,
JSON output mode. A 3B judge is noisy; treat the number as a trend signal, not ground truth.
`chat` is injectable so tests run without Ollama.
"""
from __future__ import annotations

import json
import os
import re
from typing import Callable

DEFAULT_MODEL = "qwen2.5:3b"
Chat = Callable[[list[dict]], str]
_CITE = re.compile(r"\s*(\[\d+\])+|\s*\(\d+\)")

CLAIMS_PROMPT = """Break the ANSWER into short, self-contained factual claims. Each claim must be one fact,
understandable on its own (replace pronouns with the drug or subject). Skip disclaimers and filler.
Return JSON: {"claims": ["...", "..."]}

QUESTION: {question}
ANSWER: {answer}"""

VERDICT_PROMPT = """You check whether claims are supported by CONTEXT, which is excerpts from FDA drug labels.
A claim is supported only if the CONTEXT states it or it follows directly from the CONTEXT.
Do not use outside knowledge. Judge every claim, in order.
Return JSON: {"verdicts": [{"claim": "...", "supported": true|false}]}

CONTEXT:
{context}

CLAIMS:
{claims}"""


def ollama_chat(model: str | None = None, host: str | None = None, timeout: float = 180) -> Chat:
    import requests
    model = model or DEFAULT_MODEL
    host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")

    def chat(messages: list[dict]) -> str:
        r = requests.post(f"{host}/api/chat", timeout=timeout,
                          json={"model": model, "messages": messages, "stream": False, "format": "json",
                                "options": {"temperature": 0, "num_ctx": 8192}})
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "")
    chat.name = f"ollama:{model}"  # type: ignore[attr-defined]
    return chat


def _json(text: str) -> dict:
    try:
        d = json.loads(text)
        return d if isinstance(d, dict) else {}
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", text or "", re.S)
        if m:
            try:
                d = json.loads(m.group(0))
                return d if isinstance(d, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def extract_claims(chat: Chat, question: str, answer: str) -> list[str]:
    ans = _CITE.sub("", answer or "").strip()
    if not ans:
        return []
    d = _json(chat([{"role": "user", "content": CLAIMS_PROMPT.replace("{question}", question).replace("{answer}", ans)}]))
    claims = d.get("claims") or []
    return [c.strip() for c in claims if isinstance(c, str) and len(c.split()) >= 3]


def judge_claims(chat: Chat, claims: list[str], contexts: list[str]) -> list[bool]:
    if not claims:
        return []
    if not any(c.strip() for c in contexts):
        return [False] * len(claims)
    ctx = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))
    cl = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
    d = _json(chat([{"role": "user", "content": VERDICT_PROMPT.replace("{context}", ctx).replace("{claims}", cl)}]))
    v = d.get("verdicts") or []
    out = []
    for i in range(len(claims)):
        x = v[i] if i < len(v) else None
        s = x.get("supported") if isinstance(x, dict) else x
        out.append(s is True or (isinstance(s, str) and s.strip().lower() in ("true", "yes", "supported")))
    return out  # missing verdicts count as unsupported (conservative)


def faithfulness(chat: Chat, question: str, answer: str, contexts: list[str]) -> dict:
    claims = extract_claims(chat, question, answer)
    verdicts = judge_claims(chat, claims, contexts)
    score = sum(verdicts) / len(verdicts) if verdicts else None
    return {"faithfulness": score, "claims": [{"claim": c, "supported": s} for c, s in zip(claims, verdicts)]}


def eval_judge(rows: list[dict], chat: Chat) -> dict | None:
    """rows from evals.run.eval_answers: needs question, answer, abstained, cited_contexts.
    Adds row["judge"] in place; returns the aggregate or None if nothing was answered."""
    scores, n_claims, errors = [], 0, 0
    for r in rows:
        if r.get("abstained") or not r.get("answer"):
            continue
        try:
            j = faithfulness(chat, r["question"], r["answer"], r.get("cited_contexts") or [])
        except Exception as e:  # noqa: BLE001
            errors += 1
            r["judge"] = {"error": str(e)[:200]}
            continue
        r["judge"] = j
        n_claims += len(j["claims"])
        if j["faithfulness"] is not None:
            scores.append(j["faithfulness"])
    if not scores and not errors:
        return None
    return {"faithfulness": sum(scores) / len(scores) if scores else None, "n_answers": len(scores),
            "n_claims": n_claims, "errors": errors, "judge": getattr(chat, "name", "custom")}
