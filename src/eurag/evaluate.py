"""Retrieval and citation evaluation.

Gold labels are *sections* ("Article 5"), not chunk ids, and are language-independent:
an English question whose gold is Article 5 counts as a hit if the retriever
returns "Artikel 5" from the German text. That is what makes the cross-lingual
numbers meaningful.

Eval file format (JSONL), one object per line:
  {"id": "q1", "question": "...", "lang": "tr", "doc_id": "32024R1689", "gold": ["Article 5"]}
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from eurag.ingest import SECTION_WORDS
from eurag.types import Chunk, ScoredChunk

_KIND = {w.lower(): kind for words in SECTION_WORDS.values() for kind, w in words.items()}


def section_key(doc_id: str, section: str) -> tuple[str, str, str]:
    """('32024R1689', 'art', '5') for both 'Article 5' and 'Artikel 5'."""
    word, _, num = section.strip().rpartition(" ")
    return doc_id, _KIND.get(word.lower(), word.lower()), num.lower()


def chunk_key(c: Chunk) -> tuple[str, str, str]:
    return section_key(c.doc_id, c.section)


@dataclass
class EvalItem:
    id: str
    question: str
    lang: str
    doc_id: str
    gold: list[str]

    @property
    def gold_keys(self) -> set[tuple[str, str, str]]:
        return {section_key(self.doc_id, g) for g in self.gold}


def read_eval(path: Path) -> list[EvalItem]:
    with path.open(encoding="utf-8") as f:
        return [EvalItem(**json.loads(line)) for line in f if line.strip()]


def dedupe_sections(hits: Iterable[ScoredChunk]) -> list[tuple[str, str, str]]:
    """Ranked list of distinct sections (several chunks / languages of one article collapse)."""
    seen, out = set(), []
    for h in hits:
        key = chunk_key(h.chunk)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def recall_at_k(ranked: list, gold: set, k: int) -> float:
    return len(set(ranked[:k]) & gold) / len(gold) if gold else 0.0


def mrr_at_k(ranked: list, gold: set, k: int) -> float:
    for i, key in enumerate(ranked[:k], start=1):
        if key in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list, gold: set, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, key in enumerate(ranked[:k], start=1) if key in gold)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_retrieval(
    search: Callable[[str], list[ScoredChunk]],
    items: list[EvalItem],
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, dict[str, float]]:
    """Returns {"all": {...}, "en": {...}, "de": {...}, ...} so cross-lingual gaps are visible."""
    sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: dict[str, int] = defaultdict(int)
    for item in items:
        ranked = dedupe_sections(search(item.question))
        gold = item.gold_keys
        for group in ("all", item.lang):
            counts[group] += 1
            for k in ks:
                sums[group][f"recall@{k}"] += recall_at_k(ranked, gold, k)
                sums[group][f"ndcg@{k}"] += ndcg_at_k(ranked, gold, k)
            sums[group][f"mrr@{max(ks)}"] += mrr_at_k(ranked, gold, max(ks))
    return {g: {m: v / counts[g] for m, v in ms.items()} for g, ms in sums.items()}


def citation_scores(cited: list[Chunk], gold: set[tuple[str, str, str]]) -> dict[str, float]:
    """Precision: share of cited passages that are gold. Recall: share of gold sections cited."""
    keys = {chunk_key(c) for c in cited}
    return {
        "has_citation": float(bool(keys)),
        "citation_precision": len(keys & gold) / len(keys) if keys else 0.0,
        "citation_recall": len(keys & gold) / len(gold) if gold else 0.0,
    }


# --------------------------------------------------------------------------- #
# Synthetic question generation
# --------------------------------------------------------------------------- #

QA_PROMPT = {
    "en": "Write one question in English",
    "de": "Schreibe eine Frage auf Deutsch",
    "tr": "Write one question in Turkish",
}

QA_INSTRUCTIONS = (
    "{lead} that a lawyer or compliance officer might ask, which is answered by the passage "
    "below. Do not copy phrases from the passage and do not mention article numbers. "
    "Return only the question.\n\nPassage ({label}):\n{text}"
)


def make_synthetic_items(
    chunks: list[Chunk],
    generate: Callable[[list[dict[str, str]]], str],
    n: int,
    langs: tuple[str, ...] = ("en", "de", "tr"),
    seed: int = 13,
) -> list[EvalItem]:
    """Sample articles and ask an LLM for a question each, cycling question languages.

    Only one chunk per article is used, and only articles (not recitals), because
    those are the units people cite. Synthetic sets are biased towards lexical
    overlap; hand-check a sample before trusting the numbers.
    """
    by_section: dict[tuple, Chunk] = {}
    for c in chunks:
        key = chunk_key(c)
        if key[1] == "art" and c.lang == "en" and key not in by_section:
            by_section[key] = c
    pool = sorted(by_section.values(), key=lambda c: c.id)
    random.Random(seed).shuffle(pool)

    items = []
    for i, c in enumerate(pool[:n]):
        lang = langs[i % len(langs)]
        prompt = QA_INSTRUCTIONS.format(lead=QA_PROMPT[lang], label=c.label, text=c.text[:2000])
        q = generate([{"role": "user", "content": prompt}]).strip().strip('"')
        q = re.sub(r"^(question|frage|soru)\s*:\s*", "", q, flags=re.I)
        items.append(EvalItem(f"syn-{i:04d}", q, lang, c.doc_id, [c.section]))
    return items


def write_eval(items: list[EvalItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.__dict__, ensure_ascii=False) + "\n")
