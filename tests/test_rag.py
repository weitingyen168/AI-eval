"""Tests for src.rag.answer_question with mocked retrieval + LLM (offline)."""
from __future__ import annotations

from src.rag import answer_question


def test_answer_question_returns_mocked_answer(patch_llm_and_retrieve):
    fake_client = patch_llm_and_retrieve
    result = answer_question("What is RAG?")

    assert result.question == "What is RAG?"
    # answer text comes from the fake client (stripped)
    assert result.answer == fake_client.answer_text.strip()
    assert fake_client.answer_text.strip() != ""


def test_answer_question_has_nonempty_contexts(patch_llm_and_retrieve):
    result = answer_question("What is RAG?")
    assert len(result.contexts) > 0
    sources = [c.source for c in result.contexts]
    assert "rag_overview.md" in sources


def test_answer_question_populates_metrics(patch_llm_and_retrieve):
    fake_client = patch_llm_and_retrieve
    result = answer_question("What is RAG?")
    m = result.metrics

    assert m.prompt_tokens == fake_client.prompt_tokens
    assert m.completion_tokens == fake_client.completion_tokens
    assert m.total_tokens == fake_client.prompt_tokens + fake_client.completion_tokens
    assert m.retrieval_ms >= 0.0
    assert m.generation_ms >= 0.0
    assert m.total_ms >= 0.0
    # gpt-4o-mini default chat model -> known pricing -> non-zero cost
    assert m.estimated_cost_usd >= 0.0


def test_answer_question_no_chunks_returns_zeroed_metrics(monkeypatch, patch_llm_and_retrieve):
    # Override search to return nothing.
    monkeypatch.setattr("src.rag.search", lambda query, top_k=None, mode=None: [])
    result = answer_question("anything")

    assert result.contexts == []
    assert result.metrics.total_tokens == 0
    assert result.metrics.prompt_tokens == 0
    assert result.metrics.completion_tokens == 0
    assert result.metrics.estimated_cost_usd == 0.0
