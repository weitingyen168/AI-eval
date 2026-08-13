"""Thin, swappable wrapper around chat + embedding providers.

Only OpenAI is implemented here. To add another provider, implement the same
two methods and select it via LLM_PROVIDER in .env.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List

from openai import OpenAI

from .config import settings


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

    def chat(self, system: str, user: str, temperature: float = 0.0) -> str:
        resp = self._client.chat.completions.create(
            model=settings.chat_model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content or ""


@lru_cache(maxsize=1)
def get_client():
    if settings.llm_provider == "openai":
        return OpenAIClient()
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
