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


class QueryResponse(BaseModel):
    question: str
    answer: str
    contexts: List[ContextItem]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": settings.chat_model}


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
    )
