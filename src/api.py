"""
FastAPI backend.

Usage:
    uvicorn src.api:app --reload

    curl -X POST http://localhost:8000/ask \
         -H "Content-Type: application/json" \
         -d '{"question": "What is Docker Compose?"}'

    curl -N -X POST http://localhost:8000/ask/stream \
         -H "Content-Type: application/json" \
         -d '{"question": "What is Docker Compose?"}'

Set API_KEY in .env to require an `X-API-Key` header on requests. If unset,
auth is skipped (convenient for local dev, NOT recommended for anything
exposed to the internet).
"""

from __future__ import annotations

import json
import logging
import os
import time

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field

from src.rag import RagEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("api")

app = FastAPI(title="RAG PDF Assistant", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict to your actual frontend origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)

REQUEST_COUNT = Counter("rag_requests_total", "Total requests", ["endpoint", "status"])
REQUEST_LATENCY = Histogram("rag_request_latency_seconds", "Request latency", ["endpoint"])

_engine: RagEngine | None = None


def get_engine() -> RagEngine:
    global _engine
    if _engine is None:
        _engine = RagEngine()  # loaded once, lazily, on first request
    return _engine


def check_api_key(x_api_key: str | None = Header(default=None)):
    expected = os.getenv("API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")


class Turn(BaseModel):
    user: str
    assistant: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list)
    sources: list[str] | None = Field(
        default=None, description="Restrict retrieval to these source filenames, if given."
    )


class SourceOut(BaseModel):
    file: str
    page: int | None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    cached: bool
    latency_s: float


@app.on_event("startup")
def warm_up():
    # Load the index and models at startup rather than on the first request,
    # so the first real user doesn't eat the cold-start latency.
    try:
        get_engine()
    except FileNotFoundError as e:
        logger.warning("Startup warning: %s", e)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.monotonic()
    response = await call_next(request)
    duration = time.monotonic() - start
    logger.info("%s %s -> %d (%.3fs)", request.method, request.url.path, response.status_code, duration)
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    from fastapi import Response

    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/sources")
def list_sources(_: None = Depends(check_api_key)):
    """List ingested PDF filenames, for building a document-filter UI."""
    try:
        engine = get_engine()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"sources": engine.available_sources}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, _: None = Depends(check_api_key)):
    endpoint = "/ask"
    try:
        engine = get_engine()
    except FileNotFoundError as e:
        REQUEST_COUNT.labels(endpoint=endpoint, status="503").inc()
        raise HTTPException(status_code=503, detail=str(e))

    history = [(t.user, t.assistant) for t in req.history]
    with REQUEST_LATENCY.labels(endpoint=endpoint).time():
        result = engine.ask(req.question, chat_history=history, sources=req.sources)
    REQUEST_COUNT.labels(endpoint=endpoint, status="200").inc()

    return AskResponse(
        answer=result.text,
        sources=[SourceOut(file=s.file, page=s.page, snippet=s.snippet) for s in result.sources],
        cached=result.cached,
        latency_s=result.latency_s,
    )


@app.post("/ask/stream")
def ask_stream(req: AskRequest, _: None = Depends(check_api_key)):
    """Server-Sent-Events style stream: text chunks as `data: ...` lines,
    finishing with a `data: {"sources": [...]}` line."""
    endpoint = "/ask/stream"
    try:
        engine = get_engine()
    except FileNotFoundError as e:
        REQUEST_COUNT.labels(endpoint=endpoint, status="503").inc()
        raise HTTPException(status_code=503, detail=str(e))

    history = [(t.user, t.assistant) for t in req.history]

    def event_gen():
        for chunk in engine.ask_stream(req.question, chat_history=history, sources=req.sources):
            if isinstance(chunk, str):
                yield f"data: {json.dumps({'text': chunk})}\n\n"
            else:
                sources = [{"file": s.file, "page": s.page, "snippet": s.snippet} for s in chunk]
                yield f"data: {json.dumps({'sources': sources})}\n\n"
        REQUEST_COUNT.labels(endpoint=endpoint, status="200").inc()

    return StreamingResponse(event_gen(), media_type="text/event-stream")
