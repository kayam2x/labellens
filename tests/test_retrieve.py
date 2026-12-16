"""Retrieval tests. Offline: forces hash embedder / overlap reranker stand-ins.

Set LABELLENS_MODELS=real to run against bge-small + bge-reranker-base (needs HF access).
"""
import json
import os
import sqlite3
from pathlib import Path

import pytest

if os.environ.get("LABELLENS_MODELS") != "real":
    os.environ["LABELLENS_MODELS"] = "fake"

from labellens.index import build_index, chunks_from_db, load_index, split_subsections, window  # noqa: E402
from labellens.retrieve import (Filters, diff_versions, merge_compare, parse_query, retrieve,  # noqa: E402
                                retrieve_compare, rrf)

FIX = Path(__file__).parent / "fixtures" / "retrieval_labels.json"


def make_db(path: Path) -> Path:
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE labels(set_id TEXT, version TEXT, effective_time TEXT, brand TEXT, generic TEXT,
                        rx_otc TEXT, hash TEXT, PRIMARY KEY(set_id, version));
    CREATE TABLE sections(id TEXT PRIMARY KEY, set_id TEXT, version TEXT, loinc_code TEXT, title TEXT, text TEXT);
    CREATE TABLE tables(id TEXT PRIMARY KEY, section_id TEXT, html TEXT, rows_json TEXT);
    """)
    titles = {"43685-7": "Warnings and Precautions", "34073-7": "Drug Interactions", "34068-7": "Dosage and Administration",
              "34066-1": "Boxed Warning", "34070-3": "Contraindications"}
    for L in json.loads(FIX.read_text()):
        con.execute("INSERT INTO labels VALUES (?,?,?,?,?,?,?)", (L["set_id"], L["version"], L["effective_time"],
                    L["brand"], L["generic"], "HUMAN PRESCRIPTION DRUG", "h"))
        for code, text in L["sections"].items():
            sid = f"{L['set_id']}:{L['version']}:{code}"
            con.execute("INSERT INTO sections VALUES (?,?,?,?,?,?)", (sid, L["set_id"], L["version"], code, titles[code], text))
        for code, rows in L.get("tables", {}).items():
            sid = f"{L['set_id']}:{L['version']}:{code}"
            con.execute("INSERT INTO tables VALUES (?,?,?,?)", (sid + ":t0", sid, "<table/>", json.dumps(rows)))
    con.commit()
    con.close()
    return path


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("rt")
    db = make_db(d / "fx.db")
    idx = build_index(str(db), d / "index")
    return db, idx, d


def test_subsection_split_and_window():
    parts = split_subsections("5 W&P 5.1 Myopathy text a. 5.2 Hepatic text b.")
    assert [p[0] for p in parts] == [None, "5.1", "5.2"]
    w = window(" ".join(f"t{i}" for i in range(1000)), max_tokens=100, overlap=10)
    assert len(w) > 1 and all(len(x.split()) <= 75 for x in w)
    assert w[0].split()[-10:] == w[1].split()[:10]  # overlap


def test_chunks_metadata_and_tables(env):
    db, idx, _ = env
    ch = chunks_from_db(str(db))
    assert all(c.set_id and c.version and c.section and c.drug_names for c in ch)
    tables = [c for c in ch if c.kind == "table"]
    assert tables and tables[0].rows[0][0].startswith("eGFR") and "| 30 to 45 |" in tables[0].text
    assert any(c.subsection == "5.1" for c in ch)


def test_retrieve_basic(env):
    _, idx, _ = env
    res = retrieve("Does warfarin interact with fluconazole?", None, k=3, index=idx)
    assert res and res[0].set_id == "rt-warf" and "fluconazole" in res[0].text.lower()
    assert {"rrf", "rerank"} <= set(res[0].scores)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_modes(env, mode):
    _, idx, _ = env
    res = retrieve("lactic acidosis", {"drug": "metformin"}, k=2, index=idx, mode=mode)
    assert res and all(c.set_id == "rt-metf" for c in res)


def test_filters(env):
    _, idx, _ = env
    res = retrieve("myopathy", Filters(section="warnings and precautions"), k=8, index=idx)
    assert res and all(c.section in ("43685-7", "34071-1") for c in res)
    # latest by default -> metformin v2 only
    res = retrieve("lactic acidosis", {"drug": "METFIX"}, k=8, index=idx)
    assert {c.version for c in res} == {"2"}
    res = retrieve("lactic acidosis", {"drug": "metformin", "version": "1"}, k=8, index=idx)
    assert {c.version for c in res} == {"1"}
    res = retrieve("lactic acidosis", {"drug": "metformin", "as_of": "20231231"}, k=8, index=idx)
    assert {c.version for c in res} == {"1"}
    assert retrieve("anything", {"drug": "nonexistentdrug"}, index=idx) == []
    res = retrieve("eGFR 30 to 45 max dose", {"drug": "metformin", "kind": "table"}, k=2, index=idx)
    assert res and res[0].rows


def test_compare_fanout(env):
    _, idx, _ = env
    g = retrieve_compare("myopathy", ["atorvastatin", "simvastatin"], {"section": "warnings"}, k_per_drug=2, index=idx)
    assert set(g) == {"atorvastatin", "simvastatin"}
    assert all(g[d] and all(d in " ".join(c.drug_names).lower() for c in g[d]) for d in g)
    merged = merge_compare(g)
    assert {merged[0].set_id, merged[1].set_id} == {"rt-atorva", "rt-simva"}


def test_rrf():
    fused = rrf([[(1, 9.0), (2, 5.0)], [(2, 0.9), (3, 0.5)]])
    assert fused[0][0] == 2


def test_diff(env):
    db, _, _ = env
    d = {x.section: x for x in diff_versions(str(db), "rt-metf")}
    assert d["34066-1"].status == "changed" and d["34066-1"].old_version == "1" and d["34066-1"].new_version == "2"
    assert any("hepatic impairment" in s for s in d["34066-1"].added)
    assert d["34070-3"].status == "added"
    assert "34068-7" not in d  # unchanged hidden by default
    only = diff_versions(str(db), "rt-metf", sections="boxed warning")
    assert [x.section for x in only] == ["34066-1"]


def test_parse_query(env):
    _, idx, _ = env
    p = parse_query("Which statins mention myopathy in Warnings and Precautions?", idx)
    assert p.is_comparison and "warnings and precautions" in p.sections
    p = parse_query("Does warfarin's label list an interaction with fluconazole?", idx)
    assert p.drugs == ["warfarin"] and p.ingredients == ["warfarin"]   # salt form -> ingredient
    p = parse_query("What changed in the Boxed Warning for metformin since 2023?", idx)
    assert p.is_change and p.year == "2023" and "boxed warning" in p.sections


def test_parse_versions_and_titles(env):
    _, idx, _ = env
    p = parse_query("What changed in the Dosage and Administration section of the metfix label "
                    "between version 1 (Jan 2020) and version 2 (Mar 2023)?", idx)
    assert p.is_change and p.versions == ["1", "2"] and p.sections == ["dosage and administration"]
    assert p.drugs == ["metfix"] and p.ingredients == ["metformin"]    # brand kept as the filter key
    assert parse_query("Warfarin bleeding risk", idx).versions == []


def test_filters_versions_and_n_latest(env):
    _, idx, _ = env
    both = retrieve("lactic acidosis", {"drug": "metformin", "latest": True, "n_latest": 2}, k=20, index=idx)
    assert {c.version for c in both} == {"1", "2"}
    one = retrieve("lactic acidosis", {"drug": "metformin", "versions": ["1"]}, k=20, index=idx)
    assert one and {c.version for c in one} == {"1"}


def test_change_query_routes_and_pairs(env):
    from labellens.retrieve import route_query, version_pairs
    _, idx, _ = env
    q = "What changed in the Boxed Warning section of the metformin label between version 1 and version 2?"
    f, info = route_query(q, idx)
    assert info["change"] and f.versions == ["1", "2"] and f.latest is False
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        res = retrieve(q, k=8, mode=mode, index=idx)
        assert [(c.set_id, c.section, c.version) for c in res[:2]] == [
            ("rt-metf", "34066-1", "1"), ("rt-metf", "34066-1", "2")], mode
        pairs = version_pairs(res)
        assert pairs and pairs[0]["old_version"] == "1" and pairs[0]["new_version"] == "2"
    # no explicit versions -> newest two of the label
    res = retrieve("What changed in the metformin boxed warning?", k=4, index=idx)
    assert {c.version for c in res[:2]} == {"1", "2"} and res[0].scores["pair"] == "old"
    # explicit filters / auto_route off keep the old latest-only behaviour
    assert {c.version for c in retrieve(q, {}, k=8, index=idx) if c.set_id == "rt-metf"} == {"2"}
    assert {c.version for c in retrieve(q, k=8, index=idx, auto_route=False) if c.set_id == "rt-metf"} == {"2"}


def test_non_change_query_not_routed(env):
    from labellens.retrieve import route_query
    _, idx, _ = env
    assert route_query("Does warfarin's label list an interaction with fluconazole?", idx)[1]["change"] is False
    assert route_query("Which statins mention myopathy in Warnings and Precautions?", idx)[1]["change"] is False


def test_drug_boost_pulls_named_drug_into_pool(env):
    _, idx, _ = env
    # generic wording matches every label; the named drug must still lead the candidate pool
    res = retrieve("Does the simvastatin label list any drug interactions?", k=3, mode="hybrid", index=idx)
    assert res[0].set_id == "rt-simva"
    res = retrieve("Does the simvastatin label list any drug interactions?", k=3, mode="hybrid",
                   index=idx, auto_route=False)
    assert res  # unboosted path still works


def test_rerank_candidates_limit(env):
    _, idx, _ = env
    res = retrieve("myopathy statin", k=10, index=idx, rerank_candidates=2)
    assert sum("rerank" in c.scores for c in res) == 2
    assert [c.score for c in res] == sorted((c.score for c in res), reverse=True)


def test_save_load(env):
    _, idx, d = env
    idx.qdrant.close()
    idx2 = load_index(d / "index")
    res = retrieve("bleeding", {"drug": "warfarin"}, k=1, index=idx2)
    assert res[0].set_id == "rt-warf"
