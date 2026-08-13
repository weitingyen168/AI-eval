"""Thin, swappable wrapper around chat + embedding providers.

Only OpenAI is implemented here. To add another provider, implement the same
two methods and select it via LLM_PROVIDER in .env.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List

from openai import OpenAI

from .config import settings


@dataclass
class ChatResult:
    """A chat completion plus token usage from the provider response."""

    text: str
    prompt_tokens: int
    completion_tokens: int


class OpenAIClient:
    def __init__(self) -> None:
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        self._client = OpenAI(api_key=settings.openai_api_key)

    def embed(self, texts: List[str]) -> List[List[float]]:
        resp = self._client.embeddings.create(model=settings.embedding_model, input=texts)
        return [d.embedding for d in resp.data]

    def chat(self, system: str, user: str, temperature: float = 0.0) -> ChatResult:
        resp = self._client.chat.completions.create(
            model=settings.chat_model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        usage = resp.usage
        return ChatResult(
            text=resp.choices[0].message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )


@lru_cache(maxsize=1)
def get_client():
    if settings.llm_provider == "openai":
        return OpenAIClient()
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
