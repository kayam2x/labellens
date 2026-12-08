"""Review: the MCP server imports on mcp 1.x and 2.x and speaks clean JSON-RPC on stdout."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")
SRC = str(Path(__file__).resolve().parents[1] / "src")


def test_server_module_imports_with_installed_sdk():
    from labellens import mcp_server
    assert type(mcp_server.mcp).__name__ in ("FastMCP", "MCPServer")


def test_stdio_stdout_contains_only_jsonrpc():
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    env = {**os.environ, "PYTHONPATH": SRC, "LABELLENS_MODELS": "fake"}
    p = subprocess.run([sys.executable, "-m", "labellens.mcp_server"], input="\n".join(map(json.dumps, msgs)) + "\n",
                       capture_output=True, text=True, timeout=60, env=env)
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    assert lines, p.stderr[-500:]
    parsed = [json.loads(l) for l in lines]        # any stray print() would raise here
    assert all(m.get("jsonrpc") == "2.0" for m in parsed)
    tools = next(m for m in parsed if m.get("id") == 2)["result"]["tools"]
    assert {t["name"] for t in tools} == {"search_labels", "ask_label", "get_label_section", "diff_label"}
