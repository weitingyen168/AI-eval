"""RAG core: retrieve -> assemble grounded prompt -> answer with citations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .llm import get_client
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


def _format_context(chunks: List[RetrievedChunk]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(f"[{c.source}]\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def answer_question(question: str, top_k: int | None = None) -> Answer:
    chunks = retrieve(question, top_k=top_k)
    if not chunks:
        return Answer(question=question, answer="No documents have been ingested yet.", contexts=[])

    context = _format_context(chunks)
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    response = get_client().chat(system=SYSTEM_PROMPT, user=user_prompt)
    return Answer(question=question, answer=response.strip(), contexts=chunks)
