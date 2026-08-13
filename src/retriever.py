"""Vector store access + retrieval (vector, keyword/BM25, and hybrid via RRF)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List

from .config import settings
from .llm import get_client


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float  # cosine similarity (vector), BM25 score (keyword), or RRF score (hybrid)


@lru_cache(maxsize=1)
def get_collection():
    # Lazy import: importing chromadb pulls in a grpc DLL that some machines
    # block, so keep it out of module import so src.api/src.rag stay importable.
    import chromadb

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def retrieve(query: str, top_k: int | None = None) -> List[RetrievedChunk]:
    top_k = top_k or settings.top_k
    collection = get_collection()
    query_embedding = get_client().embed([query])[0]
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]
    return [
        RetrievedChunk(text=d, source=(m or {}).get("source", "unknown"), score=1.0 - dist)
        for d, m, dist in zip(docs, metas, dists)
    ]


# --------------------------------------------------------------------------- #
# Keyword (BM25) retrieval
# --------------------------------------------------------------------------- #

def _tokenize(text: str) -> List[str]:
    """Lowercase word tokenizer used by the BM25 index and queries."""
    return re.findall(r"\w+", text.lower())


# Cache the BM25 index keyed by collection size so it is rebuilt after re-ingest.
_bm25_cache: Dict[str, object] = {"count": -1, "index": None, "chunks": []}


def _get_bm25():
    """Build (and cache) a BM25 index over every chunk in the collection."""
    from rank_bm25 import BM25Okapi  # lazy: optional dependency, keep import light

    collection = get_collection()
    count = collection.count()
    if _bm25_cache["count"] != count or _bm25_cache["index"] is None:
        data = collection.get(include=["documents", "metadatas"])
        docs = data.get("documents", []) or []
        metas = data.get("metadatas", []) or []
        chunks = [
            RetrievedChunk(text=d, source=(m or {}).get("source", "unknown"), score=0.0)
            for d, m in zip(docs, metas)
        ]
        _bm25_cache["index"] = BM25Okapi([_tokenize(c.text) for c in chunks]) if chunks else None
        _bm25_cache["chunks"] = chunks
        _bm25_cache["count"] = count
    return _bm25_cache["index"], _bm25_cache["chunks"]


def keyword_retrieve(query: str, candidate_k: int | None = None) -> List[RetrievedChunk]:
    candidate_k = candidate_k or settings.candidate_k
    index, chunks = _get_bm25()
    if index is None or not chunks:
        return []
    scores = index.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:candidate_k]
    return [
        RetrievedChunk(text=chunks[i].text, source=chunks[i].source, score=float(scores[i]))
        for i in ranked
    ]


# --------------------------------------------------------------------------- #
# Hybrid retrieval (Reciprocal Rank Fusion)
# --------------------------------------------------------------------------- #

def reciprocal_rank_fusion(rankings: List[List[str]], rrf_k: int = 60) -> Dict[str, float]:
    """Fuse several ranked lists of keys into one score map.

    RRF score for a key = sum over lists of 1 / (rrf_k + rank), rank starting at 1.
    Pure function (no I/O) so it is trivially unit-testable.
    """
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
    return scores


def hybrid_retrieve(
    query: str, top_k: int | None = None, candidate_k: int | None = None
) -> List[RetrievedChunk]:
    top_k = top_k or settings.top_k
    candidate_k = candidate_k or settings.candidate_k

    vector_hits = retrieve(query, top_k=candidate_k)
    keyword_hits = keyword_retrieve(query, candidate_k=candidate_k)

    # Key by chunk text (unique per chunk) so the two lists can be fused.
    by_key: Dict[str, RetrievedChunk] = {}
    for chunk in vector_hits + keyword_hits:
        by_key.setdefault(chunk.text, chunk)

    fused = reciprocal_rank_fusion(
        [[c.text for c in vector_hits], [c.text for c in keyword_hits]],
        rrf_k=settings.rrf_k,
    )
    ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [
        RetrievedChunk(text=by_key[key].text, source=by_key[key].source, score=score)
        for key, score in ranked
    ]


def search(
    query: str, top_k: int | None = None, mode: str | None = None
) -> List[RetrievedChunk]:
    """Dispatch to the configured retrieval strategy."""
    mode = mode or settings.retrieval_mode
    if mode == "vector":
        return retrieve(query, top_k=top_k)
    if mode == "keyword":
        return keyword_retrieve(query, candidate_k=top_k)
    if mode == "hybrid":
        return hybrid_retrieve(query, top_k=top_k)
    raise ValueError(f"Unknown retrieval_mode: {mode!r} (use vector|keyword|hybrid)")
