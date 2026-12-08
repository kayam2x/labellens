# LabelLens MCP server

Lets Claude Desktop, Claude Code and other MCP clients look up FDA drug labels through LabelLens. Every result carries section-level provenance (`set_id`, `version`, section) and `"disclaimer": "Not medical advice. US FDA labels only."`. Stdio transport, read-only.

## Tools

| Tool | Returns |
|---|---|
| `search_labels(query, k=5)` | ranked chunks: set_id, version, section code + title, drug names, score, snippet |
| `ask_label(question)` | answer, citations, abstained, abstain_reason (same pipeline and scope gate as the web app) |
| `get_label_section(set_id, section, version=None)` | full section text and tables; `section` is a LOINC code or a title |
| `diff_label(set_id, version_from=None, version_to=None)` | section-by-section diff (defaults to the two newest versions) |

Failures return `{"error": "...", "disclaimer": ...}` with a plain message, never a stack trace (details go to the server log on stderr).

## Setup

The server needs the official MCP Python SDK, version 1.x (`mcp.server.fastmcp`). SDK 2.x renamed it, so pin it:

```bash
cd /path/to/labellens
.venv/bin/pip install -e . "mcp>=1.2,<2"
make ingest && make index        # the tools need the label DB and index
```

## Claude Desktop

Add to `claude_desktop_config.json` (macOS: `~/Library/Application Support/Claude/`; Windows: `%APPDATA%\Claude\`), replacing `/path/to/labellens`, then restart Claude Desktop:

```json
{
  "mcpServers": {
    "labellens": {
      "command": "/path/to/labellens/.venv/bin/python",
      "args": ["-m", "labellens.mcp_server"],
      "cwd": "/path/to/labellens",
      "env": {
        "PYTHONPATH": "/path/to/labellens/src",
        "LABELLENS_DB": "/path/to/labellens/data/labellens.db",
        "LABELLENS_INDEX_DIR": "/path/to/labellens/data/index",
        "LABELLENS_MODELS": "real",
        "LABELLENS_LLM": "ollama:qwen2.5:7b-instruct"
      }
    }
  }
}
```

`ask_label` needs Ollama running with the model pulled. `search_labels`, `get_label_section` and `diff_label` do not call the LLM. `LABELLENS_MODELS` must match how the index was built (a mismatch returns a clear "rebuild the index" error).

## Claude Code

```bash
claude mcp add labellens --env PYTHONPATH=/path/to/labellens/src -- /path/to/labellens/.venv/bin/python -m labellens.mcp_server
```

## Example prompts

1. "Use LabelLens to check whether warfarin and fluconazole interact, and cite the label section."
2. "Search LabelLens for metformin dosing in renal impairment, then pull the full Dosage and Administration section."
3. "What changed in the metformin label between its last two versions? Use LabelLens diff and summarize only the changed sections."

If a tool returns `abstained: true`, the labels did not support an answer; say so rather than filling in from memory.
