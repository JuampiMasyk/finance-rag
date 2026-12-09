"""Embedders turn text into unit vectors. Anything with ``name``, ``dim`` and ``embed`` fits."""

from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np

from .text import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray: ...


class HashingEmbedder:
    """Dependency free embedder: hashes words, word pairs and character trigrams into a fixed vector.

    It is not a neural model and does not know that "car" and "vehicle" are related.
    What it adds over BM25 is tolerance to word form ("reimburse", "reimbursement",
    "reimbursed" share most trigrams) and a little word order through the pairs.
    It exists so the whole project runs offline and in CI; swap in a neural embedder
    through the same interface when you have one.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str, query: bool) -> list[tuple[str, float]]:
        tokens = tokenize(text, expand=query)
        feats = [(f"w:{t}", 1.0) for t in tokens]
        feats += [(f"b:{a}_{b}", 0.5) for a, b in zip(tokens, tokens[1:], strict=False)]
        for t in tokens:
            if not t.isdigit() and len(t) > 3:
                padded = f"<{t}>"
                feats += [(f"c:{padded[i : i + 3]}", 0.3) for i in range(len(padded) - 2)]
        return feats

    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text, query):
                h = zlib.crc32(feature.encode())
                sign = 1.0 if (h >> 31) & 1 else -1.0
                out[row, h % self.dim] += sign * weight
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)
