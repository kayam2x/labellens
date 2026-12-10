"""FastAPI: POST /ask (SSE), GET /label/{set_id}, GET /diff/{set_id}, GET /metrics."""
from __future__ import annotations
import json
import logging
import os
import statistics
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from sse_starlette.sse import EventSourceResponse

from labellens.answer import Answerer
from . import store

from labellens.answer.scope import ScopeGate
REPO = Path(__file__).resolve().parents[3]
ANSWERS_V2_FILE = "report_7b_v2.txt"   # answer-level report shown on the web /architecture page


_FILTER_KEYS = {"drug", "section", "set_id", "version", "as_of", "versions", "latest", "n_latest", "kind"}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    filters: dict | None = None      # e.g. {"drug": "warfarin", "section": "34073-7"}
    stream: bool = True

    @field_validator("filters")
    @classmethod
    def _check_filters(cls, f):
        """Only known Filters fields, short strings, small lists: keeps a client from sending
        arbitrary kwargs or a 10^6-item OR-list into retrieval."""
        if f is None:
            return f
        unknown = set(f) - _FILTER_KEYS
        if unknown:
            raise ValueError(f"unknown filter keys: {sorted(unknown)}")
        for k, v in f.items():
            if k == "latest":
                if not isinstance(v, bool):
                    raise ValueError("latest must be a boolean")
            elif k == "n_latest":
                if not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 10:
                    raise ValueError("n_latest must be an integer 1-10")
            else:
                vals = [v] if isinstance(v, str) else v
                if not isinstance(vals, list) or not 1 <= len(vals) <= 20 or \
                        not all(isinstance(x, str) and 0 < len(x) <= 200 for x in vals):
                    raise ValueError(f"{k} must be a string or a list of 1-20 strings (<=200 chars)")
        return f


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
    state = {"answerer": answerer, "stats": _Stats(), "warm": answerer is not None}
    # One local model on a laptop CPU: queue nobody, tell extra callers to retry instead of piling up.
    slots = threading.BoundedSemaphore(max(1, int(os.getenv("LABELLENS_MAX_CONCURRENT", "1"))))
    log = logging.getLogger("labellens.api")

    def get_answerer() -> Answerer:
        if state["answerer"] is None:
            state["answerer"] = Answerer(scope=ScopeGate.from_env())
        return state["answerer"]

    def warm_up():
        """Load index, embedder, reranker and the Ollama model before the first question."""
        try:
            ans = get_answerer()
            ans.get_chunks("warm up")
            llm = ans.llm
            if getattr(llm, "host", None):   # an empty /api/generate loads the model without generating
                import requests
                requests.post(f"{llm.host}/api/generate", timeout=120,
                              json={"model": llm.model, "keep_alive": os.getenv("LABELLENS_KEEP_ALIVE", "30m")})
        except Exception:
            log.exception("warm-up failed; the first question will load models lazily")
        finally:
            state["warm"] = True

    @asynccontextmanager
    async def lifespan(_app):
        if state["answerer"] is None and os.getenv("LABELLENS_MODELS") != "fake" \
                and os.getenv("LABELLENS_WARMUP", "1") != "0":
            threading.Thread(target=warm_up, daemon=True).start()
        else:
            state["warm"] = True
        yield

    app = FastAPI(title="LabelLens", version="0.1.0", lifespan=lifespan,
                  description="Cited Q&A over FDA drug labels. Not medical advice.")
    app.add_middleware(CORSMiddleware, allow_origins=os.getenv("LABELLENS_CORS", "http://localhost:3000").split(","),
                       allow_methods=["*"], allow_headers=["*"])

    @app.get("/health")
    def health():
        return {"ok": True, "warm": state["warm"]}

    @app.post("/ask")
    def ask(req: AskRequest, request: Request):
        ans = get_answerer()
        wants_sse = req.stream and "application/json" not in request.headers.get("accept", "")
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "busy: another question is being answered; retry in a few seconds",
                                headers={"Retry-After": "10"})
        if not wants_sse:
            try:
                resp = ans.ask(req.question, req.filters)
            finally:
                slots.release()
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
            except Exception:  # tell the client something failed, without leaking internals
                log.exception("ask stream failed")
                yield {"event": "error", "data": json.dumps({"error": "internal_error",
                                                              "detail": "Something went wrong while answering. Please try again."})}
            finally:
                slots.release()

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
        answers = None   # end-to-end answer run written by `evals/tune.py report` (current LLM)
        ap = REPO / "evals" / "report_7b.txt"
        if ap.exists():
            try:
                answers = json.loads(ap.read_text())
            except json.JSONDecodeError:
                answers = None
        # The architecture page reads this report (held-out test split) and shows its file name.
        answers_v2, v2p = None, REPO / "evals" / ANSWERS_V2_FILE
        if v2p.exists():
            try:
                answers_v2 = json.loads(v2p.read_text())
            except json.JSONDecodeError:
                answers_v2 = None
        return {"runtime": state["stats"].snapshot(), "evals": evals, "answers": answers,
                "answers_v2": answers_v2, "answers_v2_file": ANSWERS_V2_FILE if answers_v2 else None,
                "evals_markdown": mp.read_text() if mp.exists() else None}

    return app


app = create_app()
