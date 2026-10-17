"""Read-only access to the ingest SQLite DB + section-level diffs."""
from __future__ import annotations
import difflib
import os
import sqlite3
from pathlib import Path


def db_path() -> Path:
    env = os.getenv("LABELLENS_DB")
    if env:
        return Path(env)
    from labellens.ingest import DEFAULT_DB
    return Path(DEFAULT_DB)


def _con(path: Path | None = None) -> sqlite3.Connection:
    p = path or db_path()
    if not Path(p).exists():
        raise FileNotFoundError(str(p))
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _vkey(v: str):
    try:
        return (0, int(v))
    except (TypeError, ValueError):
        return (1, str(v))


def versions(set_id: str, path=None) -> list[dict]:
    with _con(path) as con:
        rows = con.execute("SELECT set_id, version, effective_time, brand, generic, rx_otc, hash "
                           "FROM labels WHERE set_id=?", (set_id,)).fetchall()
    return sorted((dict(r) for r in rows), key=lambda r: (str(r["effective_time"] or ""), _vkey(r["version"])))


def sections(set_id: str, version: str, path=None) -> list[dict]:
    with _con(path) as con:
        rows = con.execute("SELECT id, loinc_code, title, text FROM sections WHERE set_id=? AND version=? "
                           "ORDER BY rowid", (set_id, version)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["tables"] = [dict(t) for t in con.execute(
                "SELECT id, html, rows_json FROM tables WHERE section_id=?", (r["id"],)).fetchall()]
            out.append(d)
    return out


def label(set_id: str, version: str | None = None, path=None) -> dict | None:
    vs = versions(set_id, path)
    if not vs:
        return None
    cur = next((v for v in vs if v["version"] == version), None) if version else vs[-1]
    if cur is None:
        return None
    return {**cur, "versions": [{"version": v["version"], "effective_time": v["effective_time"]} for v in vs],
            "sections": sections(set_id, cur["version"], path)}


def diff(set_id: str, v_from: str | None = None, v_to: str | None = None, path=None) -> dict | None:
    vs = versions(set_id, path)
    if len(vs) < 1:
        return None
    names = [v["version"] for v in vs]
    v_to = v_to or names[-1]
    v_from = v_from or (names[-2] if len(names) > 1 else names[-1])
    if v_from not in names or v_to not in names:
        return None
    a = {s["loinc_code"]: s for s in sections(set_id, v_from, path)}
    b = {s["loinc_code"]: s for s in sections(set_id, v_to, path)}
    out = []
    for code in list(dict.fromkeys([*a, *b])):
        ta, tb = (a.get(code) or {}).get("text", ""), (b.get(code) or {}).get("text", "")
        if ta == tb:
            continue
        status = "added" if code not in a else "removed" if code not in b else "changed"
        ops = []
        sm = difflib.SequenceMatcher(None, ta.split(), tb.split(), autojunk=False)
        wa, wb = ta.split(), tb.split()
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                ops.append({"op": tag, "from": " ".join(wa[i1:i2]), "to": " ".join(wb[j1:j2])})
        out.append({"loinc_code": code, "title": (b.get(code) or a.get(code))["title"], "status": status,
                    "ops": ops, "unified": "\n".join(difflib.unified_diff(
                        ta.splitlines(), tb.splitlines(), v_from, v_to, lineterm=""))})
    return {"set_id": set_id, "from": v_from, "to": v_to, "versions": names, "sections": out}
