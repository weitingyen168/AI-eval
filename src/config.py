"""Central configuration loaded from environment / .env file."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Provider
    llm_provider: str = "openai"
    openai_api_key: str = ""
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # Vector store
    chroma_persist_dir: str = "./chroma_db"
    collection_name: str = "documents"

    # Retrieval / chunking
    top_k: int = 4
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Hybrid retrieval
    # retrieval_mode: "vector" | "keyword" | "hybrid"
    retrieval_mode: str = "hybrid"
    candidate_k: int = 10  # candidates pulled from each retriever before fusion
    rrf_k: int = 60  # Reciprocal Rank Fusion damping constant

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000


settings = Settings()
