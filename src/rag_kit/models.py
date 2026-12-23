"""Core Pydantic domain models for multi-tenant, ACL-aware RAG."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from rag_kit.errors import TenantContextError

RetrievalMode = Literal["dense_only", "sparse_only", "hybrid_rrf", "hybrid_rrf_rerank"]


class CallerContext(BaseModel):
    """Identity boundary passed into every store/pipeline call."""

    tenant_id: str = Field(..., min_length=1, max_length=128)
    user_groups: list[str] = Field(default_factory=lambda: ["public"], min_length=1)

    @field_validator("tenant_id")
    @classmethod
    def _clean_tenant(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned or "," in cleaned:
            raise TenantContextError("tenant_id must be a non-empty identifier without commas.")
        return cleaned

    @field_validator("user_groups")
    @classmethod
    def _clean_groups(cls, v: list[str]) -> list[str]:
        groups = [g.strip().lower() for g in v if g.strip() and "," not in g]
        if not groups:
            raise TenantContextError("At least one valid ACL group is required.")
        return sorted(set(groups))


class DocumentInput(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=256)
    title: str = Field(default="", max_length=512)
    content: str = Field(..., min_length=1)
    source_uri: str = Field(default="")
    allowed_groups: list[str] = Field(default_factory=lambda: ["public"], min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("allowed_groups")
    @classmethod
    def _normalize_groups(cls, v: list[str]) -> list[str]:
        groups = sorted({g.strip().lower() for g in v if g.strip() and "," not in g})
        if not groups:
            raise ValueError("allowed_groups must contain at least one non-empty group name.")
        return groups


class Chunk(BaseModel):
    tenant_id: str
    doc_id: str
    chunk_id: str
    title: str
    section: str
    content: str
    content_hash: str
    source_uri: str
    allowed_groups: list[str]
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    tenant_id: str
    doc_id: str
    chunk_id: str
    title: str
    section: str
    content: str
    source_uri: str
    allowed_groups: list[str]
    score: float
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: float | None = None
    injection_flagged: bool = False


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    section: str = ""
    source_uri: str = ""
    snippet: str = ""


class GenerationResult(BaseModel):
    answer: str
    citations: list[Citation]
    abstained: bool
    invalid_citations: list[str] = Field(default_factory=list)
    estimated_cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class QueryResponse(BaseModel):
    request_id: str
    mode: RetrievalMode
    answer: str
    abstained: bool
    citations: list[Citation]
    invalid_citations: list[str] = Field(default_factory=list)
    retrieved: list[RetrievedChunk]
    latency_ms: float
    estimated_cost_usd: float
    injection_flags: int = 0
