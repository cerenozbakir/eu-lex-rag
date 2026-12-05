"""Sparse (BM25) and dense (cosine) indexes, persisted to a directory."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from eurag.embed import Embedder
from eurag.ingest import read_chunks, save_chunks
from eurag.types import Chunk

_TOKEN = re.compile(r"\w+", re.UNICODE)

# Small function-word lists. BM25's IDF already down-weights these; removing
# them mainly keeps the index smaller and query scores less noisy.
STOPWORDS = {
    "en": set(
        "a an and are as at be by for from has have in is it its of on or that the "
        "this to was were which with shall may not such any".split()
    ),
    "de": set(
        "der die das den dem des ein eine einer eines einem einen und oder ist sind "
        "im in zu zur zum von mit auf für bei als auch nicht sich dass werden wird".split()
    ),
}


def tokenize(text: str, lang: str | None = None) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    toks = _TOKEN.findall(text)
    stop = STOPWORDS.get(lang or "", set()) | (STOPWORDS["en"] if lang is None else set())
    return [t for t in toks if t not in stop and len(t) > 1]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self._bm25 = BM25Okapi(
            [tokenize(c.text + " " + c.title, c.lang) for c in chunks], k1=k1, b=b
        )

    def search(self, query: str, k: int = 50) -> list[tuple[int, float]]:
        # Query language is unknown, so strip both stopword lists.
        q = [t for t in tokenize(query) if t not in STOPWORDS["de"]]
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


class DenseIndex:
    def __init__(self, embeddings: np.ndarray, embedder: Embedder):
        self.embeddings = embeddings.astype(np.float32)
        self.embedder = embedder

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> DenseIndex:
        texts = [f"{c.section} {c.title}. {c.text}".strip() for c in chunks]
        return cls(embedder.encode_passages(texts), embedder)

    def search(self, query: str, k: int = 50) -> list[tuple[int, float]]:
        q = self.embedder.encode_queries([query])[0]
        sims = self.embeddings @ q
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]


class Index:
    """Chunks + BM25 + dense embeddings, saved together."""

    def __init__(
        self, chunks: list[Chunk], embedder: Embedder, embeddings: np.ndarray | None = None
    ):
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)
        self.dense = (
            DenseIndex(embeddings, embedder)
            if embeddings is not None
            else DenseIndex.build(chunks, embedder)
        )

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        save_chunks(self.chunks, directory / "chunks.jsonl")
        np.save(directory / "embeddings.npy", self.dense.embeddings)
        meta = {"embedder": self.dense.embedder.name, "n_chunks": len(self.chunks)}
        (directory / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: Path, embedder: Embedder) -> Index:
        meta = json.loads((directory / "meta.json").read_text())
        if meta["embedder"] != embedder.name:
            raise ValueError(
                f"Index was built with {meta['embedder']!r} but {embedder.name!r} was given"
            )
        chunks = read_chunks(directory / "chunks.jsonl")
        return cls(chunks, embedder, np.load(directory / "embeddings.npy"))
