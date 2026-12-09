"""HTTP API. Run with ``finrag-api`` or ``uvicorn finance_rag.api:app``."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .pipeline import Pipeline

Mode = Literal["bm25", "vector", "hybrid"]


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
