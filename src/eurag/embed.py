"""Text embedders.

``SentenceTransformerEmbedder`` is what you want for real runs (multilingual-e5 by
default, which puts queries and passages from different languages in one space).
``HashingEmbedder`` is a dependency-free character n-gram baseline used in tests
and as a sanity check that the dense model actually beats something trivial.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...

    def encode_passages(self, texts: list[str]) -> np.ndarray: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class HashingEmbedder:
    """Bag of hashed character 3–5-grams. Fast, deterministic, no model download."""

    def __init__(self, dim: int = 2048, ngram_range: tuple[int, int] = (3, 5)):
        self.dim = dim
        self.ngram_range = ngram_range
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = f" {text.lower()} "
        lo, hi = self.ngram_range
        for n in range(lo, hi + 1):
            for i in range(len(t) - n + 1):
                h = int.from_bytes(
                    hashlib.blake2b(t[i : i + n].encode(), digest_size=8).digest(), "little"
                )
                v[h % self.dim] += 1.0
        return v

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vec(t) for t in texts]))

    encode_queries = _encode
    encode_passages = _encode


class SentenceTransformerEmbedder:
    """Wraps sentence-transformers. Handles the e5 'query:'/'passage:' prefix convention."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-base",
        device: str | None = None,
        batch_size: int = 32,
    ):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.model = SentenceTransformer(model_name, device=device)
        self.name = model_name
        self.batch_size = batch_size
        self._e5 = "e5" in model_name.lower()

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        if self._e5:
            texts = [f"{prefix}: {t}" for t in texts]
        emb = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 256,
            convert_to_numpy=True,
        )
        return emb.astype(np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "query")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "passage")


def get_embedder(name: str, **kw) -> Embedder:
    if name.startswith("hashing"):
        return HashingEmbedder()
    return SentenceTransformerEmbedder(name, **kw)
