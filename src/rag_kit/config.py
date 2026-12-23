"""Environment-driven settings with explicit defaults for deterministic offline mode."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    database_url: str = ""
    embedding_api_base: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 256
    llm_api_base: str = ""
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    rrf_k: int = 60
    default_top_k: int = 5
    min_relevance_score: float = 0.18
    api_bearer_token: str = ""
    otel_service_name: str = "enterprise-rag-eval-kit"
    otel_exporter_otlp_endpoint: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            database_url=os.getenv("DATABASE_URL", "").strip(),
            embedding_api_base=os.getenv("EMBEDDING_API_BASE", "").strip(),
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip(),
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "256")),
            llm_api_base=os.getenv("LLM_API_BASE", "").strip(),
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
            rrf_k=int(os.getenv("RRF_K", "60")),
            default_top_k=int(os.getenv("DEFAULT_TOP_K", "5")),
            min_relevance_score=float(os.getenv("MIN_RELEVANCE_SCORE", "0.18")),
            api_bearer_token=os.getenv("API_BEARER_TOKEN", "").strip(),
            otel_service_name=os.getenv("OTEL_SERVICE_NAME", "enterprise-rag-eval-kit").strip(),
            otel_exporter_otlp_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip(),
            langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY", "").strip(),
            langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY", "").strip(),
            langfuse_host=os.getenv("LANGFUSE_HOST", "").strip(),
        )
