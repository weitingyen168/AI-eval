"""Tests for the FastAPI endpoints with a mocked RAG pipeline (offline)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app
from src.metrics import QueryMetrics
from src.rag import Answer
from src.retriever import RetrievedChunk

client = TestClient(app)

METRICS_FIELDS = {
    "retrieval_ms",
    "generation_ms",
    "total_ms",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "estimated_cost_usd",
}


def test_health_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "model" in body


def test_query_returns_answer_contexts_and_metrics(monkeypatch):
    def _fake_answer_question(question: str, top_k=None) -> Answer:
        return Answer(
            question=question,
            answer="Mocked answer about RAG. [rag_overview.md]",
            contexts=[
                RetrievedChunk(
                    text="RAG grounds answers in retrieved context.",
                    source="rag_overview.md",
                    score=0.9123,
                )
            ],
            metrics=QueryMetrics(
                retrieval_ms=1.234,
                generation_ms=5.678,
                total_ms=6.912,
                prompt_tokens=1000,
                completion_tokens=500,
                total_tokens=1500,
                estimated_cost_usd=0.00045,
            ),
        )

    monkeypatch.setattr("src.api.answer_question", _fake_answer_question)

    resp = client.post("/query", json={"question": "What is RAG?"})
    assert resp.status_code == 200
    body = resp.json()

    assert body["question"] == "What is RAG?"
    assert body["answer"] == "Mocked answer about RAG. [rag_overview.md]"

    assert len(body["contexts"]) == 1
    ctx = body["contexts"][0]
    assert ctx["source"] == "rag_overview.md"
    assert "text" in ctx
    assert "score" in ctx

    assert set(body["metrics"].keys()) == METRICS_FIELDS
    assert body["metrics"]["prompt_tokens"] == 1000
    assert body["metrics"]["completion_tokens"] == 500
    assert body["metrics"]["total_tokens"] == 1500
    assert body["metrics"]["estimated_cost_usd"] == 0.00045


def test_query_validation_rejects_empty_question():
    resp = client.post("/query", json={"question": ""})
    assert resp.status_code == 422
