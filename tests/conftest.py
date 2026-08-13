"""Shared fixtures for offline tests.

These fixtures NEVER touch the network, an API key, or chromadb. They provide a
fake LLM client (chat/embed) and canned retrieval results, plus helpers to
monkeypatch the seams in src.llm / src.retriever / src.rag.
"""
from __future__ import annotations

from typing import List

import pytest

from src.llm import ChatResult
from src.retriever import RetrievedChunk


class FakeClient:
    """Stand-in for OpenAIClient with fixed, deterministic outputs."""

    def __init__(
        self,
        answer_text: str = "The RAG system retrieves then generates. [rag_overview.md]",
        prompt_tokens: int = 1000,
        completion_tokens: int = 500,
        embed_dim: int = 8,
    ) -> None:
        self.answer_text = answer_text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.embed_dim = embed_dim
        self.chat_calls: list[dict] = []
        self.embed_calls: list[List[str]] = []

    def chat(self, system: str, user: str, temperature: float = 0.0) -> ChatResult:
        self.chat_calls.append({"system": system, "user": user, "temperature": temperature})
        return ChatResult(
            text=self.answer_text,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
        )

    def embed(self, texts: List[str]) -> List[List[float]]:
        self.embed_calls.append(list(texts))
        return [[0.1] * self.embed_dim for _ in texts]


@pytest.fixture
def fake_client() -> FakeClient:
    """A default fake LLM client with fixed token counts and vectors."""
    return FakeClient()


@pytest.fixture
def canned_chunks() -> List[RetrievedChunk]:
    """A canned, non-empty list of retrieved chunks."""
    return [
        RetrievedChunk(
            text="RAG combines retrieval with generation to ground answers.",
            source="rag_overview.md",
            score=0.92,
        ),
        RetrievedChunk(
            text="Chunks are embedded and stored in a vector database.",
            source="ingest.md",
            score=0.81,
        ),
    ]


@pytest.fixture
def patch_llm_and_retrieve(monkeypatch, fake_client, canned_chunks):
    """Monkeypatch the LLM client and retrieval seams to stay fully offline.

    Patches:
      - src.llm.get_client
      - src.retriever.get_client
      - src.rag.get_client (rag imports get_client directly)
      - src.retriever.retrieve and src.rag.retrieve (rag imports it directly)

    Returns the FakeClient so tests can inspect recorded calls.
    """

    def _get_client():
        return fake_client

    def _retrieve(query: str, top_k=None):
        return list(canned_chunks)

    monkeypatch.setattr("src.llm.get_client", _get_client)
    monkeypatch.setattr("src.retriever.get_client", _get_client)
    monkeypatch.setattr("src.rag.get_client", _get_client)
    monkeypatch.setattr("src.retriever.retrieve", _retrieve)
    monkeypatch.setattr("src.rag.retrieve", _retrieve)

    return fake_client
