"""Command line entry points."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .embeddings import HashingEmbedder
from .pipeline import Pipeline
from .store import build_index


def _paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    parser.add_argument("--index", type=Path, default=Path("data/index.db"))


def index() -> None:
    parser = argparse.ArgumentParser(description="Build the SQLite index from the corpus.")
    _paths(parser)
    args = parser.parse_args()
    count = build_index(args.corpus, args.index, HashingEmbedder())
    print(f"Indexed {count} chunks into {args.index}")


def ask() -> None:
    parser = argparse.ArgumentParser(description="Ask a question from the terminal.")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=("bm25", "vector", "hybrid"), default="hybrid")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    _paths(parser)
    args = parser.parse_args()
    result = Pipeline.from_paths(args.corpus, args.index).ask(args.question, mode=args.mode)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return
    print(result.answer)
    for c in result.citations:
        print(f"  [{c.rank}] {c.document} > {c.section}")


def api() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve the HTTP API.")
    parser.add_argument("--host", default="127.0.0.1")
    # Hosting platforms pass the port to listen on in the PORT variable.
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()
    uvicorn.run("finance_rag.api:app", host=args.host, port=args.port)
