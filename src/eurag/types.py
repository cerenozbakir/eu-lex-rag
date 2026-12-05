from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Chunk:
    """A retrievable passage with enough metadata to cite it."""

    id: str
    doc_id: str  # e.g. CELEX number "32024R1689"
    lang: str  # ISO code, "en" / "de" / ...
    section: str  # e.g. "Article 5" / "Artikel 5" / "Recital 12"
    title: str  # e.g. "Prohibited AI practices"
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Chunk:
        return cls(**d)

    @property
    def label(self) -> str:
        title = f" - {self.title}" if self.title else ""
        return f"{self.section}{title} ({self.lang.upper()})"


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    scores: dict[str, float] = field(default_factory=dict)  # per-stage scores, for debugging


@dataclass
class Answer:
    question: str
    text: str
    sources: list[ScoredChunk]
    cited: list[int]  # 1-based indices into `sources` that the answer actually cites

    @property
    def cited_chunks(self) -> list[Chunk]:
        return [self.sources[i - 1].chunk for i in self.cited if 0 < i <= len(self.sources)]
