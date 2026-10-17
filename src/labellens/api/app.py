"""FastAPI: POST /ask (SSE), GET /label/{set_id}, GET /diff/{set_id}, GET /metrics."""
from __future__ import annotations
import json
import os
import statistics
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from labellens.answer import Answerer
from . import store

REPO = Path(__file__).resolve().parents[3]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    filters: dict | None = None      # e.g. {"drug": "warfarin", "section": "34073-7"}
    stream: bool = True


class _Stats:
    def __init__(self):
        self.lock, self.lat, self.n, self.abst = threading.Lock(), [], 0, 0

    def add(self, resp: dict):
        with self.lock:
            self.n += 1
            self.abst += int(resp.get("abstained", False))
            self.lat = (self.lat + [resp.get("latency_ms", 0)])[-1000:]

    def snapshot(self):
        with self.lock:
            lat = sorted(self.lat)
            pct = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))] if lat else None
            return {"queries": self.n, "abstain_rate": (self.abst / self.n) if self.n else None,
                    "latency_ms_p50": statistics.median(lat) if lat else None, "latency_ms_p95": pct(0.95)}


def create_app(answerer: Answerer | None = None) -> FastAPI:
    app = FastAPI(title="LabelLens", version="0.1.0",
                  description="Cited Q&A over FDA drug labels. Not medical advice.")
    app.add_middleware(CORSMiddleware, allow_origins=os.getenv("LABELLENS_CORS", "http://localhost:3000").split(","),
                       allow_methods=["*"], allow_headers=["*"])
    state = {"answerer": answerer, "stats": _Stats()}

    def get_answerer() -> Answerer:
        if state["answerer"] is None:
            state["answerer"] = Answerer()
        return state["answerer"]

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/ask")
    def ask(req: AskRequest, request: Request):
        ans = get_answerer()
        wants_sse = req.stream and "application/json" not in request.headers.get("accept", "")
        if not wants_sse:
            resp = ans.ask(req.question, req.filters)
            state["stats"].add(resp)
            return JSONResponse(resp)

        def events():
            try:
                for kind, val in ans.stream(req.question, req.filters):
                    if kind == "token":
                        yield {"event": "token", "data": json.dumps({"text": val})}
                    else:
                        state["stats"].add(val)
                        yield {"event": "answer", "data": json.dumps({"answer": val["answer"],
                                                                       "abstained": val["abstained"]})}
                        yield {"event": "citations", "data": json.dumps(val["citations"])}
                        yield {"event": "done", "data": json.dumps(val)}
            except Exception as e:  # surface errors to the client instead of a dead stream
                yield {"event": "error", "data": json.dumps({"error": type(e).__name__, "detail": str(e)})}

        return EventSourceResponse(events())

    @app.get("/label/{set_id}")
    def get_label(set_id: str, version: str | None = None):
        try:
            lab = store.label(set_id, version)
        except FileNotFoundError:
            raise HTTPException(503, "label database not found; run ingest")
        if lab is None:
            raise HTTPException(404, f"label {set_id} version {version or 'latest'} not found")
        return lab

    @app.get("/diff/{set_id}")
    def get_diff(set_id: str, v_from: str | None = Query(None, alias="from"),
                 v_to: str | None = Query(None, alias="to")):
        try:
            d = store.diff(set_id, v_from, v_to)
        except FileNotFoundError:
            raise HTTPException(503, "label database not found; run ingest")
        if d is None:
            raise HTTPException(404, f"no versions to diff for {set_id}")
        return d

    @app.get("/metrics")
    def metrics():
        evals = None
        jp, mp = REPO / "evals" / "results.json", REPO / "evals" / "results.md"
        if jp.exists():
            try:
                evals = json.loads(jp.read_text())
            except json.JSONDecodeError:
                evals = None
        return {"runtime": state["stats"].snapshot(), "evals": evals,
                "evals_markdown": mp.read_text() if mp.exists() else None}

    return app


app = create_app()
