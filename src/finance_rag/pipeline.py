"""The RAG pipeline: retrieve, decide whether the documents can answer, generate, cite."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .embeddings import Embedder, HashingEmbedder
from .generator import NOT_FOUND, Generator, generator_from_env
from .retriever import Hit, Retriever
from .store import build_index, load_index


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


class Pipeline:
    def __init__(self, retriever: Retriever, generator: Generator, min_coverage: float = 0.5):
        self.retriever, self.generator, self.min_coverage = retriever, generator, min_coverage

    @classmethod
    def from_paths(
        cls,
        corpus_dir: Path,
        db_path: Path,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        min_coverage: float = 0.5,
    ) -> Pipeline:
        embedder = embedder or HashingEmbedder()
        if not Path(db_path).exists():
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
        scored = sorted(kept, key=lambda h: (-self.retriever.coverage(question, h.chunk), h.rank))[:k]
        hits = [Hit(h.chunk, h.score, i) for i, h in enumerate(scored, start=1)]
        return hits, (self.retriever.coverage(question, hits[0].chunk) if hits else 0.0)

    def ask(self, question: str, k: int = 4, mode: str = "hybrid") -> Result:
        hits, coverage = self.retrieve(question, k, mode)
        if coverage < self.min_coverage:
            # Refuse before generating: cheaper, and the model never sees passages that do not apply.
            return Result(question, NOT_FOUND, False, round(coverage, 3), mode, self.generator.name, [])
        answer = self.generator.generate(question, hits)
        cited = [_citation(h) for h in hits if h.rank in answer.used]
        return Result(question, answer.text, answer.grounded, round(coverage, 3), mode, self.generator.name, cited)

    def documents(self) -> list[dict]:
        seen: dict[str, dict] = {}
        for c in self.retriever.chunks:
            entry = seen.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": c.title, "chunks": 0})
            entry["chunks"] += 1
        return list(seen.values())
