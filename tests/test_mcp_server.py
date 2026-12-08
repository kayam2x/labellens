"""MCP server: hermetic. Tool functions are called directly; retrieval and the LLM are faked."""
import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("mcp.server.fastmcp", reason='needs the MCP python SDK 1.x: pip install "mcp<2"')

from labellens import mcp_server as m
from labellens.answer import Answerer, StubLLM
from labellens.index.chunking import Chunk as IndexChunk
from test_answer import fake_retrieve

FIX = Path(__file__).parent / "fixtures" / "sample_labels.json"
DISC = "Not medical advice. US FDA labels only."


@pytest.fixture
def db(tmp_path, monkeypatch):
    from labellens.ingest import connect, ingest_records
    p = tmp_path / "t.db"
    con = connect(p)
    ingest_records(con, json.loads(FIX.read_text())["results"])
    con.commit(); con.close()
    monkeypatch.setenv("LABELLENS_DB", str(p))
    return p


@pytest.fixture(autouse=True)
def fake_backends(monkeypatch):
    chunks = [IndexChunk(chunk_id=f"c{i}", set_id="fx-warfarin", version="1", effective_time=None,
                         section="34073-7", section_title="Drug Interactions", subsection=None,
                         drug_names=["warfarin"], text="Fluconazole may increase warfarin exposure. " * 30,
                         score=1.0 - i / 10) for i in range(8)]
    monkeypatch.setattr(m, "_retrieve", lambda q, k: chunks[:k])
    monkeypatch.setattr(m, "_answerer", Answerer(llm=StubLLM(), retrieve_fn=fake_retrieve))


def test_registered_tools_and_schemas():
    tools = {t.name: t for t in asyncio.run(m.mcp.list_tools())}
    assert set(tools) == {"search_labels", "ask_label", "get_label_section", "diff_label"}
    req = lambda n: set(tools[n].inputSchema.get("required", []))
    assert req("search_labels") == {"query"} and req("ask_label") == {"question"}
    assert req("get_label_section") == {"set_id", "section"} and req("diff_label") == {"set_id"}
    assert tools["search_labels"].inputSchema["properties"]["k"]["default"] == 5
    assert {"version_from", "version_to"} <= set(tools["diff_label"].inputSchema["properties"])


def test_search_labels_shape_and_k():
    r = m.search_labels("warfarin fluconazole", k=3)
    assert r["disclaimer"] == DISC and r["count"] == 3
    hit = r["results"][0]
    assert {"set_id", "version", "section", "section_title", "drug_names", "score", "snippet"} <= set(hit)
    assert hit["section"] == "34073-7" and hit["section_title"] == "Drug Interactions"
    assert hit["drug_names"] == ["warfarin"] and len(hit["snippet"]) <= m.SNIPPET_CHARS
    assert m.search_labels("x", k=999)["count"] == 8   # clamped to MAX_K, fake has 8
    assert m.search_labels("x", k=0)["count"] == 1


def test_ask_label_answer_and_citations():
    r = m.ask_label("Does warfarin interact with fluconazole?")
    assert r["disclaimer"] == DISC and set(r) == {"answer", "citations", "abstained", "abstain_reason", "disclaimer"}
    assert isinstance(r["abstained"], bool)
    if not r["abstained"]:
        assert r["citations"] and {"set_id", "version", "section"} <= set(r["citations"][0])


def test_ask_label_abstains_out_of_scope(monkeypatch):
    from labellens.answer.scope import ScopeGate
    monkeypatch.setattr(m, "_answerer", Answerer(llm=StubLLM(), retrieve_fn=fake_retrieve,
                                                  scope=ScopeGate({"warfarin"})))
    r = m.ask_label("Is warfarin sold over the counter in Canada?")
    assert r["abstained"] and r["abstain_reason"] == "outside_jurisdiction" and r["citations"] == []
    assert r["disclaimer"] == DISC


def test_get_label_section_by_code_title_and_version(db):
    lab = m.store.label("fx-metformin")
    sec = lab["sections"][0]
    for key in (sec["loinc_code"], sec["title"].upper()):
        r = m.get_label_section("fx-metformin", key)
        assert r["text"] == sec["text"] and r["section"] == sec["loinc_code"] and r["disclaimer"] == DISC
    assert r["version"] == lab["version"] and len(r["available_versions"]) == 2
    old = m.get_label_section("fx-metformin", sec["loinc_code"], version="1")
    assert old["version"] == "1"


def test_get_label_section_errors(db):
    r = m.get_label_section("fx-metformin", "no such section")
    assert "not found" in r["error"] and r["available_sections"] and r["disclaimer"] == DISC
    assert "not found" in m.get_label_section("nope", "x")["error"]
    assert "not found" in m.get_label_section("fx-metformin", "x", version="99")["error"]
    assert "required" in m.get_label_section("", "x")["error"]


def test_diff_label(db):
    d = m.diff_label("fx-metformin")
    assert d["disclaimer"] == DISC and d["from"] != d["to"] and d["sections"]
    assert d == {**m.store.diff("fx-metformin"), "disclaimer": DISC}
    assert m.diff_label("fx-metformin", version_from="1", version_to="2")["from"] == "1"
    assert "cannot diff" in m.diff_label("fx-metformin", version_from="99")["error"]
    assert "cannot diff" in m.diff_label("nope")["error"]


def test_errors_are_messages_not_tracebacks(monkeypatch, tmp_path):
    monkeypatch.setenv("LABELLENS_DB", str(tmp_path / "missing.db"))
    r = m.diff_label("x")
    assert "database or index not found" in r["error"] and "Traceback" not in r["error"]

    def boom(q, k): raise RuntimeError("secret internal path /x/y")
    monkeypatch.setattr(m, "_retrieve", boom)
    r = m.search_labels("q")
    assert r["error"].startswith("search_labels failed") and "secret" not in r["error"]
    assert r["disclaimer"] == DISC

    class Bad:
        def ask(self, q): raise ValueError("nope")
    monkeypatch.setattr(m, "_answerer", Bad())
    assert "ask_label failed" in m.ask_label("q")["error"]

    def stale(q, k): raise RuntimeError("index built with A but loaded B; rebuild the index")
    monkeypatch.setattr(m, "_retrieve", stale)
    assert "rebuild the index" in m.search_labels("q")["error"]
    assert "empty" in m.ask_label("  ")["error"] and "empty" in m.search_labels("")["error"]


def test_call_through_protocol_adds_disclaimer(db):
    res = asyncio.run(m.mcp.call_tool("search_labels", {"query": "warfarin", "k": 2}))
    blob = json.dumps(res.structuredContent if hasattr(res, "structuredContent") else res, default=str)
    assert DISC in blob
