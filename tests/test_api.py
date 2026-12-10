import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from labellens.answer import Answerer, StubLLM
from labellens.api import create_app
from test_answer import fake_retrieve

FIX = Path(__file__).parent / "fixtures" / "sample_labels.json"


@pytest.fixture
def client(tmp_path, monkeypatch):
    from labellens.ingest import connect, ingest_records
    db = tmp_path / "t.db"
    con = connect(db)
    data = json.loads(FIX.read_text())
    ingest_records(con, data["results"])
    con.commit(); con.close()
    monkeypatch.setenv("LABELLENS_DB", str(db))
    return TestClient(create_app(Answerer(llm=StubLLM(), retrieve_fn=fake_retrieve)))


def parse_sse(text):
    out, ev = [], None
    for line in text.splitlines():
        if line.startswith("event:"):
            ev = line[6:].strip()
        elif line.startswith("data:"):
            out.append((ev, json.loads(line[5:].strip())))
    return out


def test_ask_sse(client):
    r = client.post("/ask", json={"question": "Does warfarin interact with fluconazole?"})
    assert r.status_code == 200 and "text/event-stream" in r.headers["content-type"]
    evs = parse_sse(r.text)
    kinds = [e for e, _ in evs]
    assert "token" in kinds and kinds[-3:] == ["answer", "citations", "done"]
    done = evs[-1][1]
    assert not done["abstained"] and done["citations"][0]["set_id"] == "fx-warfarin"


def test_ask_json(client):
    r = client.post("/ask", json={"question": "warfarin fluconazole", "stream": False})
    assert r.status_code == 200 and set(r.json()) >= {"answer", "citations", "abstained", "latency_ms", "tokens"}


def test_ask_validation(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 2001}).status_code == 422


@pytest.mark.parametrize("filters", [{"evil": 1}, {"drug": ["a"] * 21}, {"drug": "x" * 201},
                                     {"n_latest": 1000}, {"latest": "yes"}, {"drug": {"$ne": 1}}])
def test_ask_rejects_bad_filters(client, filters):
    assert client.post("/ask", json={"question": "warfarin", "filters": filters, "stream": False}).status_code == 422


def test_ask_accepts_valid_filters(client):
    r = client.post("/ask", json={"question": "warfarin fluconazole", "stream": False,
                                  "filters": {"drug": ["warfarin"], "section": "34073-7", "n_latest": 2}})
    assert r.status_code == 200


def test_label_and_diff(client):
    r = client.get("/label/fx-metformin")
    assert r.status_code == 200
    lab = r.json()
    assert len(lab["versions"]) == 2 and lab["sections"]
    d = client.get("/diff/fx-metformin").json()
    assert d["from"] != d["to"] and d["sections"]
    assert client.get("/label/nope").status_code == 404


def test_metrics(client):
    client.post("/ask", json={"question": "warfarin fluconazole", "stream": False})
    m = client.get("/metrics").json()
    assert m["runtime"]["queries"] == 1 and "evals" in m


def test_metrics_serves_answers_v2_with_its_file_name(client):
    m = client.get("/metrics").json()
    assert "answers_v2" in m
    if m["answers_v2"] is not None:   # report present in this checkout
        assert m["answers_v2_file"] == "report_7b_v2.txt"
        assert m["answers_v2"]["test"]["n"] == m["answers_v2"]["n_test"]
    else:
        assert m["answers_v2_file"] is None


def test_second_concurrent_ask_gets_429_and_errors_do_not_leak(monkeypatch):
    import threading
    from fastapi.testclient import TestClient
    from labellens.api.app import create_app

    gate, started = threading.Event(), threading.Event()

    class SlowAnswerer:
        def ask(self, q, f=None):
            started.set(); gate.wait(5)
            return {"answer": "x", "citations": [], "abstained": True, "latency_ms": 1}

        def stream(self, q, f=None):
            raise RuntimeError("secret /home/user/path failure")
            yield

    c = TestClient(create_app(answerer=SlowAnswerer()))
    out = {}
    t = threading.Thread(target=lambda: out.update(r=c.post("/ask", json={"question": "dose of warfarin?", "stream": False})))
    t.start(); assert started.wait(5)
    busy = c.post("/ask", json={"question": "dose of metformin?", "stream": False})
    assert busy.status_code == 429 and busy.headers["retry-after"] == "10"
    gate.set(); t.join()
    assert out["r"].status_code == 200
    r = c.post("/ask", json={"question": "dose of warfarin?"})   # SSE path hits the raising stream
    assert "secret" not in r.text and "internal_error" in r.text


def test_health_reports_warm_with_injected_answerer():
    c = TestClient(create_app(Answerer(llm=StubLLM(), retrieve_fn=fake_retrieve)))
    assert c.get("/health").json() == {"ok": True, "warm": True}
