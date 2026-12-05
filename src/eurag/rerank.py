"""Cross-encoder reranking of first-stage candidates."""

from __future__ import annotations

from typing import Protocol

from eurag.types import ScoredChunk


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]: ...


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly. Slower than bi-encoders but much more precise.

    The default bge-reranker-v2-m3 is multilingual, so an English or Turkish
    question can rerank German passages.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str | None = None,
        max_length: int = 512,
        batch_size: int = 16,
    ):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        self.batch_size = batch_size

    def rerank(self, query: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        pairs = [(query, f"{h.chunk.section} {h.chunk.title}. {h.chunk.text}") for h in hits]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        rescored = [
            ScoredChunk(h.chunk, float(s), {**h.scores, "rerank": float(s)})
            for h, s in zip(hits, scores, strict=True)
        ]
        return sorted(rescored, key=lambda h: -h.score)
