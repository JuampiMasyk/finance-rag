"""HTTP API and demo page. Run with ``finrag-api`` or ``uvicorn finance_rag.api:app``."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .pipeline import Pipeline

Mode = Literal["bm25", "vector", "hybrid"]

WEB_PAGE = Path(__file__).parent / "web" / "index.html"

# Shown as one click examples on the demo page. The last three are refused: wrong
# year, a full year when the reports are quarterly, and a reason the documents do not give.
EXAMPLES = [
    "How much did the company sell in Q3 2025?",
    "What share of foreign currency exposure is hedged?",
    "Who has to approve an invoice?",
    "Why did revenue grow in Q3 2025?",
    "What was the revenue in Q1 2023?",
    "What was the net income in 2025?",
    "Why did headcount change in Q2 2025?",
]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=4, ge=1, le=10)
    mode: Mode = "hybrid"


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(default=5, ge=1, le=20)
    mode: Mode = "hybrid"


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or Pipeline.from_paths(
            Path(os.environ.get("FINRAG_CORPUS", "data/corpus")),
            Path(os.environ.get("FINRAG_INDEX", "data/index.db")),
        )
        yield

    app = FastAPI(title="finance-rag", version="0.1.0", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> HTMLResponse:
        # The page is static and has no external requests, so a strict policy costs nothing.
        policy = "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'"
        headers = {"Content-Security-Policy": policy, "X-Content-Type-Options": "nosniff"}
        return HTMLResponse(WEB_PAGE.read_text(encoding="utf-8"), headers=headers)

    @app.get("/examples")
    def examples() -> list[str]:
        return EXAMPLES

    @app.get("/health")
    def health() -> dict:
        p: Pipeline = app.state.pipeline
        return {"status": "ok", "chunks": len(p.retriever.chunks), "generator": p.generator.name}

    @app.get("/documents")
    def documents() -> list[dict]:
        return app.state.pipeline.documents()

    @app.post("/search")
    def search(body: SearchRequest) -> dict:
        hits = app.state.pipeline.search(body.query, body.k, body.mode)
        return {"query": body.query, "mode": body.mode, "results": [asdict(h) for h in hits]}

    @app.post("/ask")
    def ask(body: AskRequest) -> dict:
        try:
            return app.state.pipeline.ask(body.question, body.k, body.mode).to_dict()
        except Exception as exc:  # the LLM backend is the only part that can fail at request time
            raise HTTPException(status_code=502, detail=f"Generator failed: {type(exc).__name__}") from exc

    return app


app = create_app()
