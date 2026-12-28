"""The RAG pipeline: retrieve, decide whether the documents can answer, generate, cite."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .embeddings import Embedder, HashingEmbedder
from .generator import NOT_FOUND, Generator, generator_from_env
from .retriever import Hit, Retriever
from .store import build_index, index_is_current, load_index
from .text import asks_why, reason_sentences, tokenize

# Returned when the question asks for a whole year and the best passage is a single quarter.
WRONG_PERIOD = (
    "The documents report these figures by quarter, not for the full year. "
    "Ask about a specific quarter, for example Q3 2025."
)
# Returned when the question asks for a reason and the passages only state the figure.
NO_REASON = "The documents state the figure but do not explain the reason behind it."
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


@dataclass(frozen=True)
class Citation:
    rank: int
    chunk_id: str
    document: str
    section: str
    score: float
    text: str


@dataclass(frozen=True)
class Result:
    question: str
    answer: str
    grounded: bool
    coverage: float
    mode: str
    generator: str
    citations: list[Citation]

    def to_dict(self) -> dict:
        return asdict(self)


def _citation(hit: Hit) -> Citation:
    c = hit.chunk
    return Citation(hit.rank, c.chunk_id, c.title, c.section, round(hit.score, 4), c.text)


def _gives_reason(question: str, hit: Hit) -> bool:
    c = hit.chunk
    return bool(reason_sentences(question, c.text, f"{c.title} {c.section}"))


def asks_for_full_year(question: str) -> bool:
    """True for "net income in 2025", false for "net income in Q3 2025"."""
    return bool(_YEAR.search(question)) and "quarter" not in tokenize(question)


class Pipeline:
    def __init__(self, retriever: Retriever, generator: Generator, min_coverage: float = 0.52):
        self.retriever, self.generator, self.min_coverage = retriever, generator, min_coverage

    @classmethod
    def from_paths(
        cls,
        corpus_dir: Path,
        db_path: Path,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        min_coverage: float = 0.52,
    ) -> Pipeline:
        embedder = embedder or HashingEmbedder()
        if not Path(db_path).exists() or not index_is_current(corpus_dir, db_path):
            # Missing, or the documents changed since it was built: answers would be stale.
            build_index(corpus_dir, db_path, embedder)
        chunks, vectors = load_index(db_path, embedder)
        return cls(Retriever(chunks, vectors, embedder), generator or generator_from_env(), min_coverage)

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Citation]:
        return [_citation(h) for h in self.retriever.search(query, k, mode)]

    def retrieve(self, question: str, k: int = 4, mode: str = "hybrid") -> tuple[list[Hit], float]:
        """Retrieve, drop passages about another year or another name, then rerank by coverage.

        Returns the final hits and the coverage of the best one.
        """
        found = self.retriever.search(question, max(k, 8), mode)
        kept = [h for h in found if self.retriever.satisfies(question, h.chunk)]
        why = asks_why(question)

        def order(h: Hit) -> tuple:
            # For a "why", a passage that explains comes before one that only states the figure.
            explains = _gives_reason(question, h) if why else True
            return (not explains, -self.retriever.coverage(question, h.chunk), h.rank)

        scored = sorted(kept, key=order)[:k]
        hits = [Hit(h.chunk, h.score, i) for i, h in enumerate(scored, start=1)]
        return hits, (self.retriever.coverage(question, hits[0].chunk) if hits else 0.0)

    def ask(self, question: str, k: int = 4, mode: str = "hybrid") -> Result:
        hits, coverage = self.retrieve(question, k, mode)
        if coverage < self.min_coverage:
            # Refuse before generating: cheaper, and the model never sees passages that do not apply.
            return Result(question, NOT_FOUND, False, round(coverage, 3), mode, self.generator.name, [])
        if asks_for_full_year(question) and "quarter" in tokenize(hits[0].chunk.title):
            # One quarter is not the year. Quoting it would be a confident wrong number.
            return Result(question, WRONG_PERIOD, False, round(coverage, 3), mode, self.generator.name, [])
        if asks_why(question):
            # A passage on the right topic is not an explanation. Keep only passages that give a reason.
            hits = [Hit(h.chunk, h.score, i) for i, h in enumerate((h for h in hits if _gives_reason(question, h)), 1)]
            if not hits:
                return Result(question, NO_REASON, False, round(coverage, 3), mode, self.generator.name, [])
        answer = self.generator.generate(question, hits)
        cited = [_citation(h) for h in hits if h.rank in answer.used]
        return Result(question, answer.text, answer.grounded, round(coverage, 3), mode, self.generator.name, cited)

    def documents(self) -> list[dict]:
        seen: dict[str, dict] = {}
        for c in self.retriever.chunks:
            entry = seen.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": c.title, "chunks": 0})
            entry["chunks"] += 1
        return list(seen.values())
