"""RAG core: retrieve -> assemble grounded prompt -> answer with citations."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List

from .config import settings
from .llm import get_client
from .metrics import QueryMetrics, estimate_cost
from .retriever import RetrievedChunk, retrieve

SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the user's question using ONLY the "
    "provided context. If the context does not contain the answer, say you don't "
    "know rather than guessing. Cite sources inline using [source] notation."
)


@dataclass
class Answer:
    question: str
    answer: str
    contexts: List[RetrievedChunk]
    metrics: QueryMetrics


def _format_context(chunks: List[RetrievedChunk]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(f"[{c.source}]\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def _zero_metrics(retrieval_ms: float, total_ms: float) -> QueryMetrics:
    return QueryMetrics(
        retrieval_ms=retrieval_ms,
        generation_ms=0.0,
        total_ms=total_ms,
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        estimated_cost_usd=0.0,
    )


def answer_question(question: str, top_k: int | None = None) -> Answer:
    start = time.perf_counter()

    retrieval_start = time.perf_counter()
    chunks = retrieve(question, top_k=top_k)
    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000.0

    if not chunks:
        total_ms = (time.perf_counter() - start) * 1000.0
        return Answer(
            question=question,
            answer="No documents have been ingested yet.",
            contexts=[],
            metrics=_zero_metrics(retrieval_ms, total_ms),
        )

    context = _format_context(chunks)
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

    generation_start = time.perf_counter()
    response = get_client().chat(system=SYSTEM_PROMPT, user=user_prompt)
    generation_ms = (time.perf_counter() - generation_start) * 1000.0

    total_ms = (time.perf_counter() - start) * 1000.0
    total_tokens = response.prompt_tokens + response.completion_tokens
    metrics = QueryMetrics(
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        total_ms=total_ms,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimate_cost(
            settings.chat_model, response.prompt_tokens, response.completion_tokens
        ),
    )
    return Answer(
        question=question,
        answer=response.text.strip(),
        contexts=chunks,
        metrics=metrics,
    )
