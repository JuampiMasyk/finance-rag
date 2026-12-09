"""Okapi BM25, written out so every number in a score can be explained."""

from __future__ import annotations

import math
from collections import Counter


class BM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(corpus)
        self.lengths = [len(doc) for doc in corpus]
        self.avg_len = sum(self.lengths) / self.n if self.n else 0.0
        self.freqs = [Counter(doc) for doc in corpus]
        df: Counter[str] = Counter()
        for freq in self.freqs:
            df.update(freq.keys())
        self.idf = {t: math.log(1 + (self.n - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        # Weight given to a query term that no document contains.
        self.max_idf = math.log(1 + (self.n + 0.5) / 0.5) if self.n else 0.0

    def term_weight(self, term: str) -> float:
        return self.idf.get(term, self.max_idf)

    def scores(self, query: list[str]) -> list[float]:
        out = [0.0] * self.n
        for term in set(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, freq in enumerate(self.freqs):
                tf = freq.get(term, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                    out[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return out
