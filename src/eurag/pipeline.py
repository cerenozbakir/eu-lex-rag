from __future__ import annotations

from eurag.generate import Generator, build_messages, parse_citations
from eurag.retrieve import Retriever
from eurag.types import Answer


class RAGPipeline:
    def __init__(self, retriever: Retriever, generator: Generator, top_k: int = 5):
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k

    def answer(self, question: str) -> Answer:
        hits = self.retriever.search(question, k=self.top_k)
        if not hits:
            return Answer(question, "No relevant passages were found.", [], [])
        text = self.generator.generate(build_messages(question, hits))
        return Answer(question, text, hits, parse_citations(text, len(hits)))
