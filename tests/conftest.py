"""Tiny EUR-Lex-shaped fixtures (made-up text, same HTML structure as the real pages)."""

from __future__ import annotations

import pytest

from eurag.embed import HashingEmbedder
from eurag.index import Index
from eurag.ingest import chunk_units, parse_eurlex_html


def _article(num: str, word: str, title: str, body: str) -> str:
    return (
        f'<div class="eli-subdivision" id="art_{num}">'
        f'<p class="oj-ti-art">{word} {num}</p>'
        f'<div class="eli-title"><p class="oj-sti-art">{title}</p></div>'
        f'<p class="oj-normal">{body}</p></div>'
    )


EN_HTML = (
    "<html><body>"
    '<div class="eli-subdivision" id="rct_1"><p>The purpose of this Regulation is to improve '
    "the functioning of the internal market.</p></div>"
    + _article(
        "1",
        "Article",
        "Subject matter",
        "This Regulation lays down harmonised rules on artificial intelligence systems.",
    )
    + _article(
        "5",
        "Article",
        "Prohibited practices",
        "The placing on the market of systems that "
        "deploy subliminal techniques or social scoring shall be prohibited.",
    )
    + _article(
        "50",
        "Article",
        "Transparency obligations",
        "Providers shall ensure that persons "
        "are informed that they are interacting with a chatbot.",
    )
    + "</body></html>"
)

DE_HTML = (
    "<html><body>"
    + _article(
        "5",
        "Artikel",
        "Verbotene Praktiken",
        "Das Inverkehrbringen von Systemen, die "
        "unterschwellige Techniken oder soziale Bewertung einsetzen, ist verboten.",
    )
    + _article(
        "50",
        "Artikel",
        "Transparenzpflichten",
        "Anbieter stellen sicher, dass Personen "
        "informiert werden, dass sie mit einem Chatbot interagieren.",
    )
    + "</body></html>"
)


@pytest.fixture
def chunks():
    out = []
    for html, lang in ((EN_HTML, "en"), (DE_HTML, "de")):
        out += list(chunk_units(parse_eurlex_html(html, "TEST", lang), "TEST", lang))
    return out


@pytest.fixture
def index(chunks):
    return Index(chunks, HashingEmbedder())
