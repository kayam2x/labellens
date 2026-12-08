"""MCP server (stdio) exposing LabelLens to Claude Desktop / Claude Code / any MCP client.

Four read-only tools, all thin wrappers over existing code (no retrieval logic lives here):

  search_labels     labellens.retrieve.retrieve        -> ranked chunks with section-level provenance
  ask_label         labellens.answer.Answerer          -> cited answer, or an explicit abstention
  get_label_section labellens.api.store                -> verbatim section text
  diff_label        labellens.api.store.diff           -> section-level diff between two versions

Every result carries a `disclaimer`. Failures come back as {"error": "<plain message>", ...},
never a stack trace (the traceback goes to the log on stderr; stdout is the protocol channel).

Run:  python -m labellens.mcp_server      or      labellens-mcp
"""
from __future__ import annotations

import logging
import sys
from typing import Any

try:                                      # mcp 1.x
    from mcp.server.fastmcp import FastMCP
except ImportError:                       # mcp 2.x renamed it
    from mcp.server.mcpserver import MCPServer as FastMCP

from labellens.api import store

DISCLAIMER = "Not medical advice. US FDA labels only."
MAX_K = 20
SNIPPET_CHARS = 400

log = logging.getLogger("labellens.mcp")

mcp = FastMCP(
    "labellens",
    instructions=(
        "Look up US FDA drug labels with section-level citations (set_id, version, section). "
        "Answers can be wrong or out of date: quote the cited section, and say so when the tool abstains. "
        "Not medical advice."
    ),
)

_answerer = None   # built lazily: loading models/indexes is slow and not needed for get_label_section/diff_label


# ---- seams (monkeypatched in tests) -------------------------------------------------------------

def _retrieve(query: str, k: int) -> list[Any]:
    from labellens.retrieve import retrieve
    return retrieve(query, k=k)


def _get_answerer():
    global _answerer
    if _answerer is None:
        from labellens.answer import Answerer
        from labellens.answer.scope import ScopeGate
        _answerer = Answerer(scope=ScopeGate.from_env())
    return _answerer


# ---- helpers -------------------------------------------------------------------------------------

def _ok(**fields: Any) -> dict[str, Any]:
    return {**fields, "disclaimer": DISCLAIMER}


def _err(message: str) -> dict[str, Any]:
    return {"error": message, "disclaimer": DISCLAIMER}


def _failure(what: str, exc: Exception) -> dict[str, Any]:
    """Map an exception to a short, actionable message. Details go to the log, not the client."""
    log.exception("%s failed", what)
    if isinstance(exc, FileNotFoundError):
        return _err(f"{what}: label database or index not found. Run `make ingest` and `make index` "
                    "(or set LABELLENS_DB) and restart the server.")
    if isinstance(exc, RuntimeError) and "rebuild the index" in str(exc):   # our own, actionable, no paths
        return _err(f"{what}: {str(exc)[:200]}. Check LABELLENS_MODELS matches how the index was built.")
    return _err(f"{what} failed ({type(exc).__name__}). See the server log for details.")


def _snippet(text: str, n: int = SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _field(obj: Any, name: str, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


# ---- tools ---------------------------------------------------------------------------------------

@mcp.tool()
def search_labels(query: str, k: int = 5) -> dict[str, Any]:
    """Search FDA drug labels. Returns the top-k matching label chunks, each with set_id, version,
    section code and title, drug names, relevance score and a text snippet. Use get_label_section
    to read a full section."""
    if not (query or "").strip():
        return _err("query must not be empty")
    k = max(1, min(int(k), MAX_K))
    try:
        raw = _retrieve(query.strip(), k)
    except Exception as e:  # noqa: BLE001
        return _failure("search_labels", e)
    results = []
    for c in list(raw or [])[:k]:
        code = _field(c, "section", "") or ""
        results.append({
            "set_id": _field(c, "set_id", ""),
            "version": _field(c, "version", ""),
            "section": code,
            "section_title": _field(c, "section_title", None) or code,
            "drug_names": list(_field(c, "drug_names", []) or []),
            "score": float(_field(c, "score", 0.0) or 0.0),
            "snippet": _snippet(_field(c, "text", "")),
        })
    return _ok(query=query.strip(), count=len(results), results=results)


@mcp.tool()
def ask_label(question: str) -> dict[str, Any]:
    """Ask a question about FDA drug labels. Returns a cited answer, or abstained=true with an
    abstain_reason when the labels don't support an answer (unknown drug, non-US question, weak
    evidence, unverifiable citations). Every sentence of a non-abstained answer is checked against
    the cited label section."""
    if not (question or "").strip():
        return _err("question must not be empty")
    try:
        r = _get_answerer().ask(question.strip())
    except Exception as e:  # noqa: BLE001
        return _failure("ask_label", e)
    return _ok(answer=r["answer"], citations=r["citations"], abstained=r["abstained"],
               abstain_reason=r.get("abstain_reason"))


def _match_sections(secs: list[dict], wanted: str) -> list[dict]:
    w = wanted.strip().lower()
    exact = [s for s in secs if w in ((s["loinc_code"] or "").lower(), (s["title"] or "").lower())]
    return exact or [s for s in secs if w in (s["title"] or "").lower()]


@mcp.tool()
def get_label_section(set_id: str, section: str, version: str | None = None) -> dict[str, Any]:
    """Get the full text of one label section. `section` is a LOINC code (e.g. "34066-1") or a title
    (e.g. "Boxed Warning", "Contraindications"). `version` defaults to the latest stored version."""
    if not (set_id or "").strip() or not (section or "").strip():
        return _err("set_id and section are required")
    try:
        lab = store.label(set_id.strip(), version)
    except Exception as e:  # noqa: BLE001
        return _failure("get_label_section", e)
    if lab is None:
        return _err(f"label {set_id} version {version or 'latest'} not found")
    secs = lab["sections"]
    avail = [{"section": s["loinc_code"], "title": s["title"]} for s in secs]
    hits = _match_sections(secs, section)
    if not hits:
        return {**_err(f"section '{section}' not found in {set_id} v{lab['version']}"),
                "available_sections": avail}
    s = hits[0]
    tables = [{"id": t["id"], "rows": t["rows_json"]} for t in s.get("tables", [])]
    return _ok(set_id=set_id.strip(), version=lab["version"], effective_time=lab.get("effective_time"),
               brand=lab.get("brand"), generic=lab.get("generic"),
               section=s["loinc_code"], section_title=s["title"], text=s["text"], tables=tables,
               other_matches=[{"section": h["loinc_code"], "title": h["title"]} for h in hits[1:]],
               available_versions=[v["version"] for v in lab["versions"]])


@mcp.tool()
def diff_label(set_id: str, version_from: str | None = None, version_to: str | None = None) -> dict[str, Any]:
    """Show what changed between two stored versions of a label, section by section (added, removed,
    changed, with word-level ops and a unified diff). Defaults to the two most recent versions."""
    if not (set_id or "").strip():
        return _err("set_id is required")
    try:
        d = store.diff(set_id.strip(), version_from, version_to)
    except Exception as e:  # noqa: BLE001
        return _failure("diff_label", e)
    if d is None:
        return _err(f"cannot diff {set_id}: label not found, or version_from/version_to is not a stored "
                    "version (use get_label_section to see available_versions)")
    return _ok(**d)


def main() -> None:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)   # stdout belongs to the protocol
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
