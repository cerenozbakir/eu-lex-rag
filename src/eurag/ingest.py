"""Turn EUR-Lex documents into citable chunks.

EUR-Lex serves consolidated acts as HTML where each article lives in
``<div class="eli-subdivision" id="art_N">``. We split on those structural units
first (so every chunk maps to a real citation like "Article 5"), and only then
split long articles into overlapping windows.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from bs4 import BeautifulSoup

from eurag.types import Chunk

_WS = re.compile(r"\s+")
_ART_ID = re.compile(r"^art_(\d+[a-z]?)$")
_RCT_ID = re.compile(r"^rct_(\d+)$")
_ANX_ID = re.compile(r"^anx_([IVXLC]+)$")

SECTION_WORDS = {
    "en": {"art": "Article", "rct": "Recital", "anx": "Annex"},
    "de": {"art": "Artikel", "rct": "Erwägungsgrund", "anx": "Anhang"},
    "fr": {"art": "Article", "rct": "Considérant", "anx": "Annexe"},
}

# Plain-text fallback: lines like "Article 5" / "Artikel 5"
_PLAIN_ARTICLE = re.compile(r"^\s*(Article|Artikel)\s+(\d+[a-z]?)\s*$", re.MULTILINE)


def normalize(text: str) -> str:
    return _WS.sub(" ", text.replace("\xa0", " ")).strip()


def _words(lang: str) -> dict[str, str]:
    return SECTION_WORDS.get(lang, SECTION_WORDS["en"])


def parse_eurlex_html(html: str, doc_id: str, lang: str) -> list[tuple[str, str, str]]:
    """Return (section, title, text) triples for recitals, articles and annexes."""
    soup = BeautifulSoup(html, "html.parser")
    words = _words(lang)
    units: list[tuple[str, str, str]] = []

    for div in soup.find_all(id=_RCT_ID):
        num = _RCT_ID.match(div["id"]).group(1)
        units.append((f"{words['rct']} {num}", "", normalize(div.get_text(" "))))

    for div in soup.find_all(id=_ART_ID):
        num = _ART_ID.match(div["id"]).group(1)
        title_el = div.find(class_="oj-sti-art") or div.find(class_="sti-art")
        title = normalize(title_el.get_text(" ")) if title_el else ""
        # drop the heading lines from the body so they are not duplicated
        for cls in ("oj-ti-art", "ti-art", "oj-sti-art", "sti-art"):
            for el in div.find_all(class_=cls):
                el.decompose()
        units.append((f"{words['art']} {num}", title, normalize(div.get_text(" "))))

    for div in soup.find_all(id=_ANX_ID):
        num = _ANX_ID.match(div["id"]).group(1)
        units.append((f"{words['anx']} {num}", "", normalize(div.get_text(" "))))

    if not units:  # unknown layout -> fall back to plain-text splitting
        units = parse_plain_text(soup.get_text("\n"), lang)
    return [u for u in units if u[2]]


def parse_plain_text(text: str, lang: str) -> list[tuple[str, str, str]]:
    """Split plain text on 'Article N' headings. Text before the first heading is dropped."""
    matches = list(_PLAIN_ARTICLE.finditer(text))
    units = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        first_line, _, rest = body.partition("\n")
        # EUR-Lex puts the article title on the line right after the heading
        if rest and len(first_line) < 120:
            title, body = first_line.strip(), rest
        else:
            title = ""
        units.append((f"{_words(lang)['art']} {m.group(2)}", title, normalize(body)))
    return units


def window(text: str, max_words: int = 220, overlap: int = 40) -> list[str]:
    """Split text into overlapping word windows. Short texts come back unchanged."""
    if max_words <= overlap:
        raise ValueError("max_words must be larger than overlap")
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max_words - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return out


def chunk_units(
    units: Iterable[tuple[str, str, str]],
    doc_id: str,
    lang: str,
    max_words: int = 220,
    overlap: int = 40,
) -> Iterator[Chunk]:
    for section, title, text in units:
        parts = window(text, max_words, overlap)
        for i, part in enumerate(parts):
            slug = section.lower().replace(" ", "_")
            suffix = f"#{i}" if len(parts) > 1 else ""
            yield Chunk(
                id=f"{doc_id}:{lang}:{slug}{suffix}",
                doc_id=doc_id,
                lang=lang,
                section=section,
                title=title,
                text=part,
            )


def load_document(path: Path, doc_id: str, lang: str, **kw) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".html", ".htm"}:
        units = parse_eurlex_html(raw, doc_id, lang)
    else:
        units = parse_plain_text(raw, lang)
    return list(chunk_units(units, doc_id, lang, **kw))


def save_chunks(chunks: Iterable[Chunk], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
