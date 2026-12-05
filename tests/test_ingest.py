import pytest

from eurag.ingest import parse_eurlex_html, parse_plain_text, read_chunks, save_chunks, window

from .conftest import DE_HTML, EN_HTML


def test_parses_articles_recitals_and_titles():
    units = parse_eurlex_html(EN_HTML, "TEST", "en")
    sections = [u[0] for u in units]
    assert sections == ["Recital 1", "Article 1", "Article 5", "Article 50"]
    art5 = units[2]
    assert art5[1] == "Prohibited practices"
    # heading lines are stripped from the body
    assert not art5[2].startswith("Article 5")
    assert "social scoring" in art5[2]


def test_german_section_words():
    sections = [u[0] for u in parse_eurlex_html(DE_HTML, "TEST", "de")]
    assert sections == ["Artikel 5", "Artikel 50"]


def test_plain_text_fallback():
    text = "Preamble\nArticle 1\nScope\nThis applies.\nArticle 2\nDefinitions\nWords mean things."
    units = parse_plain_text(text, "en")
    assert units == [
        ("Article 1", "Scope", "This applies."),
        ("Article 2", "Definitions", "Words mean things."),
    ]


def test_window_overlap_and_coverage():
    words = [f"w{i}" for i in range(500)]
    parts = window(" ".join(words), max_words=200, overlap=50)
    assert all(len(p.split()) <= 200 for p in parts)
    assert parts[0].split()[-50:] == parts[1].split()[:50]
    assert parts[-1].split()[-1] == "w499"


def test_window_rejects_bad_params():
    with pytest.raises(ValueError):
        window("a b c", max_words=10, overlap=10)


def test_chunk_ids_unique_and_roundtrip(chunks, tmp_path):
    assert len({c.id for c in chunks}) == len(chunks)
    path = tmp_path / "c.jsonl"
    save_chunks(chunks, path)
    assert read_chunks(path) == chunks
