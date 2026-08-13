"""Vector store access + retrieval."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List

from .config import settings
from .llm import get_client


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float  # cosine similarity (1 - distance)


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
