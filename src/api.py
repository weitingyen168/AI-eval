"""FastAPI service exposing the RAG pipeline.

NOTE: No authentication is configured. This is fine for local/demo use, but if
you deploy this publicly you MUST add auth (API key header, OAuth, or a gateway)
before exposing it, otherwise anyone can spend your LLM credits.
"""
from __future__ import annotations

from typing import List

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .config import settings
from .rag import answer_question

app = FastAPI(title="RAG Q&A System", version="0.1.0")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class ContextItem(BaseModel):
    source: str
    score: float
    text: str


class MetricsModel(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    contexts: List[ContextItem]
    metrics: MetricsModel


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": settings.chat_model,
        "retrieval_mode": settings.retrieval_mode,
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    result = answer_question(req.question, top_k=req.top_k)
    return QueryResponse(
        question=result.question,
        answer=result.answer,
        contexts=[
            ContextItem(source=c.source, score=round(c.score, 4), text=c.text)
            for c in result.contexts
        ],
        metrics=MetricsModel(
            retrieval_ms=round(result.metrics.retrieval_ms, 3),
            generation_ms=round(result.metrics.generation_ms, 3),
            total_ms=round(result.metrics.total_ms, 3),
            prompt_tokens=result.metrics.prompt_tokens,
            completion_tokens=result.metrics.completion_tokens,
            total_tokens=result.metrics.total_tokens,
            estimated_cost_usd=round(result.metrics.estimated_cost_usd, 6),
        ),
    )
