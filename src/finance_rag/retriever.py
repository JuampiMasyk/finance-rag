"""Keyword, vector and hybrid retrieval over the same set of chunks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .chunking import Chunk
from .embeddings import Embedder
from .text import query_terms, required_terms, tokenize

MODES = ("bm25", "vector", "hybrid")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Combine ranked lists without having to make their scores comparable."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class Retriever:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder):
        self.chunks, self.vectors, self.embedder = chunks, vectors, embedder
        self.tokens = [tokenize(c.search_text) for c in chunks]
        self.bm25 = BM25(self.tokens)

    def _bm25_ranking(self, query: str) -> tuple[list[int], list[float]]:
        scores = self.bm25.scores(tokenize(query, expand=True))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [i for i in order if scores[i] > 0], scores

    def _vector_ranking(self, query: str) -> tuple[list[int], list[float]]:
        sims = (self.vectors @ self.embedder.embed([query], query=True)[0]).tolist()
        order = sorted(range(len(sims)), key=lambda i: (-sims[i], i))
        return order, sims

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not self.chunks or not query.strip():
            return []
        if mode == "bm25":
            order, scores = self._bm25_ranking(query)
        elif mode == "vector":
            order, scores = self._vector_ranking(query)
        else:
            bm_order, _ = self._bm25_ranking(query)
            vec_order, _ = self._vector_ranking(query)
            fused = reciprocal_rank_fusion([bm_order[:50], vec_order[:50]])
            order = sorted(fused, key=lambda i: (-fused[i], i))
            scores = fused
        return [Hit(self.chunks[i], float(scores[i]), rank) for rank, i in enumerate(order[:k], start=1)]

    def coverage(self, query: str, chunk: Chunk) -> float:
        """Share of the query, weighted by how rare each term is, that the chunk actually contains.

        Used to decide whether the documents can answer at all. A question about 2023 scores
        low against a 2025 report even when every other word matches, because "2023" is rare.
        """
        terms = query_terms(query)
        if not terms:
            return 0.0
        present = set(tokenize(chunk.search_text))
        total = sum(self.bm25.term_weight(t) for t in terms)
        got = sum(self.bm25.term_weight(t) for t, alternatives in terms.items() if alternatives & present)
        return got / total if total else 0.0

    def satisfies(self, query: str, chunk: Chunk) -> bool:
        """True when the chunk mentions every number and proper name the query asks about."""
        return required_terms(query) <= set(tokenize(chunk.search_text))
