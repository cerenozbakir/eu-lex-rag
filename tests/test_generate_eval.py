from eurag.evaluate import (
    EvalItem,
    citation_scores,
    evaluate_retrieval,
    make_synthetic_items,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    section_key,
)
from eurag.generate import ExtractiveGenerator, build_messages, parse_citations
from eurag.pipeline import RAGPipeline
from eurag.retrieve import Retriever


def test_parse_citations():
    text = "Social scoring is banned [2]. Chatbots must disclose [1, 2] and [9]."
    assert parse_citations(text, n_sources=3) == [2, 1]


def test_section_key_is_language_independent():
    assert section_key("X", "Article 5") == section_key("X", "Artikel 5") == ("X", "art", "5")
    assert section_key("X", "Recital 3") == section_key("X", "Erwägungsgrund 3")


def test_rank_metrics():
    ranked, gold = ["a", "b", "c"], {"b"}
    assert recall_at_k(ranked, gold, 1) == 0 and recall_at_k(ranked, gold, 2) == 1
    assert mrr_at_k(ranked, gold, 3) == 0.5
    assert ndcg_at_k(["b"], gold, 5) == 1.0


def test_pipeline_end_to_end_cites_sources(index):
    pipe = RAGPipeline(Retriever(index, mode="bm25"), ExtractiveGenerator(), top_k=3)
    ans = pipe.answer("subliminal techniques social scoring")
    assert ans.cited == [1]
    assert ans.cited_chunks[0].section == "Article 5"


def test_build_messages_numbers_sources(index):
    hits = Retriever(index).search("chatbot", k=2)
    msg = build_messages("q?", hits)[-1]["content"]
    assert "[1]" in msg and "[2]" in msg and msg.endswith("Question: q?")


def test_cross_lingual_eval_counts_german_hit(index):
    # English question, retriever limited to German text: Artikel 50 must count for "Article 50".
    item = EvalItem("q", "chatbot interagieren", "en", "TEST", ["Article 50"])
    ret = Retriever(index, mode="bm25", langs={"de"})
    res = evaluate_retrieval(lambda q: ret.search(q, k=10), [item], ks=(1,))
    assert res["all"]["recall@1"] == 1.0 and "en" in res


def test_citation_scores(chunks):
    art5 = next(c for c in chunks if c.section == "Article 5")
    art50 = next(c for c in chunks if c.section == "Article 50")
    s = citation_scores([art5, art50], {section_key("TEST", "Article 5")})
    assert s == {"has_citation": 1.0, "citation_precision": 0.5, "citation_recall": 1.0}


def test_synthetic_items_cycle_languages(chunks):
    items = make_synthetic_items(chunks, lambda m: "Question: What is banned?", n=3)
    assert [i.lang for i in items] == ["en", "de", "tr"]
    assert all(i.question == "What is banned?" for i in items)
    assert all(i.gold[0].startswith("Article") for i in items)
