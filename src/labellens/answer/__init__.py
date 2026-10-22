"""LabelLens answer layer (spec 4.4)."""
from .chunks import Chunk, to_chunk
from .llm import LLMClient, OllamaLLM, StubLLM, get_llm
from .prompt import build_messages, SYSTEM
from .verify import verify, lexical_score, VerifyResult, parse_answer, normalize_citations
from .pipeline import Answerer, ABSTAIN_TEXT

__all__ = ["Chunk", "to_chunk", "LLMClient", "OllamaLLM", "StubLLM", "get_llm", "build_messages",
           "SYSTEM", "verify", "lexical_score", "VerifyResult", "parse_answer", "normalize_citations", "Answerer", "ABSTAIN_TEXT"]
