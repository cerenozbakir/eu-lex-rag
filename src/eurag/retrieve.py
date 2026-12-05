"""Hybrid retrieval: BM25 + dense, fused with Reciprocal Rank Fusion, then optional reranking."""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from eurag.index import Index
from eurag.rerank import Reranker
from eurag.types import ScoredChunk

Mode = Literal["bm25", "dense", "hybrid"]


def reciprocal_rank_fusion(
    rankings: dict[str, list[tuple[int, float]]], k: int = 60
) -> list[tuple[int, float, dict[str, float]]]:
    """Fuse ranked lists. RRF only uses ranks, so BM25 and cosine scales never need calibrating.

    score(d) = sum over systems of 1 / (k + rank_system(d)),  rank starting at 1.
    """
    fused: dict[int, float] = defaultdict(float)
    parts: dict[int, dict[str, float]] = defaultdict(dict)
    for system, ranking in rankings.items():
        for rank, (doc, raw) in enumerate(ranking, start=1):
            fused[doc] += 1.0 / (k + rank)
            parts[doc][system] = raw
    order = sorted(fused, key=lambda d: (-fused[d], d))
    return [(d, fused[d], parts[d]) for d in order]


class Retriever:
    def __init__(
        self,
        index: Index,
        reranker: Reranker | None = None,
        mode: Mode = "hybrid",
        candidates: int = 50,
        rrf_k: int = 60,
        langs: set[str] | None = None,
    ):
        self.index = index
        self.reranker = reranker
        self.mode = mode
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.langs = langs

    def _first_stage(self, query: str) -> list[ScoredChunk]:
        rankings: dict[str, list[tuple[int, float]]] = {}
        if self.mode in ("bm25", "hybrid"):
            rankings["bm25"] = self.index.bm25.search(query, self.candidates)
        if self.mode in ("dense", "hybrid"):
            rankings["dense"] = self.index.dense.search(query, self.candidates)
        fused = reciprocal_rank_fusion(rankings, self.rrf_k)
        out = []
        for doc, score, parts in fused:
            chunk = self.index.chunks[doc]
            if self.langs and chunk.lang not in self.langs:
                continue
            out.append(ScoredChunk(chunk, score, {**parts, "rrf": score}))
        return out[: self.candidates]

    def search(self, query: str, k: int = 5) -> list[ScoredChunk]:
        hits = self._first_stage(query)
        if self.reranker is not None and hits:
            hits = self.reranker.rerank(query, hits)
        return hits[:k]
