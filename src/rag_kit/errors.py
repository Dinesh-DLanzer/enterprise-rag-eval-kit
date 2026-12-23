"""Typed, fail-loud errors — retrieval and isolation failures must never be swallowed."""

from __future__ import annotations


class RagKitError(Exception):
    """Base error with machine-readable code and HTTP status hint."""

    code: str = "RAG_ERROR"
    status_code: int = 500

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class TenantContextError(RagKitError):
    code = "INVALID_TENANT_CONTEXT"
    status_code = 400


class IngestionError(RagKitError):
    code = "INGESTION_FAILED"
    status_code = 500


class RetrievalError(RagKitError):
    code = "RETRIEVAL_FAILED"
    status_code = 503


class GenerationError(RagKitError):
    code = "GENERATION_FAILED"
    status_code = 502
