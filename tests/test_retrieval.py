from eurag.embed import HashingEmbedder
from eurag.index import Index, tokenize
from eurag.retrieve import Retriever, reciprocal_rank_fusion
from eurag.types import ScoredChunk


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion({"a": [(1, 9.0), (2, 5.0)], "b": [(2, 0.9), (3, 0.8)]}, k=60)
    assert fused[0][0] == 2  # in both lists
    assert set(fused[0][2]) == {"a", "b"}


def test_tokenize_drops_stopwords_and_keeps_umlauts():
    assert tokenize("Die Pflichten der Anbieter", "de") == ["pflichten", "anbieter"]
    assert tokenize("Erwägungsgrund für Prüfung", "de") == ["erwägungsgrund", "prüfung"]


def test_bm25_finds_lexical_match(index):
    ret = Retriever(index, mode="bm25")
    top = ret.search("social scoring prohibited", k=1)[0]
    assert top.chunk.section == "Article 5" and top.chunk.lang == "en"


def test_language_filter(index):
    ret = Retriever(index, mode="hybrid", langs={"de"})
    hits = ret.search("Chatbot Transparenz", k=3)
    assert hits and all(h.chunk.lang == "de" for h in hits)
    assert hits[0].chunk.section == "Artikel 50"


def test_hybrid_keeps_stage_scores(index):
    hit = Retriever(index, mode="hybrid").search("chatbot", k=1)[0]
    assert "rrf" in hit.scores and ("bm25" in hit.scores or "dense" in hit.scores)


class ReverseReranker:
    def rerank(self, query, hits):
        return [ScoredChunk(h.chunk, -i, h.scores) for i, h in enumerate(reversed(hits))]


def test_reranker_is_applied(index):
    plain = Retriever(index, mode="dense", candidates=4).search("chatbot", k=4)
    reranked = Retriever(index, ReverseReranker(), mode="dense", candidates=4).search(
        "chatbot", k=4
    )
    assert [h.chunk.id for h in reranked] == [h.chunk.id for h in reversed(plain)]


def test_index_save_load(index, tmp_path):
    index.save(tmp_path)
    loaded = Index.load(tmp_path, HashingEmbedder())
    assert loaded.chunks == index.chunks
    assert (loaded.dense.embeddings == index.dense.embeddings).all()
