"""Offline tests for hybrid retrieval. No chromadb, no network.

We monkeypatch the vector `retrieve` and `keyword_retrieve` so the BM25/Chroma
backends are never touched.
"""
from src import retriever
from src.retriever import RetrievedChunk, reciprocal_rank_fusion, _tokenize, search


def _chunk(text, source="doc.md", score=0.0):
    return RetrievedChunk(text=text, source=source, score=score)


def test_tokenize_lowercases_and_splits():
    assert _tokenize("Hello, RAG-World! 42") == ["hello", "rag", "world", "42"]


def test_rrf_rewards_agreement_and_rank():
    # 'a' is top of both lists -> should score highest.
    ranking_1 = ["a", "b", "c"]
    ranking_2 = ["a", "c", "d"]
    scores = reciprocal_rank_fusion([ranking_1, ranking_2], rrf_k=60)
    assert scores["a"] == max(scores.values())
    # 'c' appears in both -> beats 'b' which appears in only one.
    assert scores["c"] > scores["b"]
    # A key seen once ranked first still scores below a key seen twice lower.
    assert scores["a"] > scores["d"]


def test_rrf_exact_values():
    scores = reciprocal_rank_fusion([["x", "y"]], rrf_k=60)
    assert scores["x"] == 1.0 / 61
    assert scores["y"] == 1.0 / 62


def test_hybrid_retrieve_fuses_both_sources(monkeypatch):
    vector = [_chunk("alpha"), _chunk("beta")]
    keyword = [_chunk("beta"), _chunk("gamma")]
    monkeypatch.setattr(retriever, "retrieve", lambda q, top_k=None: vector)
    monkeypatch.setattr(retriever, "keyword_retrieve", lambda q, candidate_k=None: keyword)

    result = retriever.hybrid_retrieve("q", top_k=3)
    texts = [c.text for c in result]
    # 'beta' is in both lists so it should rank first after fusion.
    assert texts[0] == "beta"
    assert set(texts) == {"alpha", "beta", "gamma"}
    # scores are descending
    assert all(result[i].score >= result[i + 1].score for i in range(len(result) - 1))


def test_search_dispatch(monkeypatch):
    monkeypatch.setattr(retriever, "retrieve", lambda q, top_k=None: [_chunk("v")])
    monkeypatch.setattr(retriever, "keyword_retrieve", lambda q, candidate_k=None: [_chunk("k")])

    assert [c.text for c in search("q", mode="vector")] == ["v"]
    assert [c.text for c in search("q", mode="keyword")] == ["k"]
    assert {c.text for c in search("q", mode="hybrid")} == {"v", "k"}


def test_search_rejects_unknown_mode():
    try:
        search("q", mode="bogus")
    except ValueError as exc:
        assert "bogus" in str(exc)
    else:
        raise AssertionError("expected ValueError for unknown mode")
