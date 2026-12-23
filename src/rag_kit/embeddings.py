"""Pluggable embedding providers: deterministic offline hash-embeddings & OpenAI-compatible live API."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

from rag_kit.errors import RetrievalError

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Compact synonym groups so offline deterministic embeddings model semantic overlap realistically
_SYNONYMS: dict[str, str] = {
    "cancel": "termination",
    "terminate": "termination",
    "refund": "reimbursement",
    "reimburse": "reimbursement",
    "money": "payment",
    "invoice": "billing",
    "charge": "billing",
    "cost": "pricing",
    "price": "pricing",
    "outage": "downtime",
    "incident": "downtime",
    "sla": "uptime",
    "availability": "uptime",
    "vacation": "pto",
    "leave": "pto",
    "holiday": "pto",
    "password": "credential",
    "rotate": "rotation",
    "key": "credential",
    "secret": "credential",
    "encrypt": "encryption",
    "encryption": "encryption",
    "backup": "retention",
    "restore": "recovery",
    "sso": "identity",
    "saml": "identity",
    "oidc": "identity",
    "login": "identity",
    "auth": "identity",
    "payroll": "compensation",
    "salary": "compensation",
    "bonus": "compensation",
    "onboarding": "setup",
    "provision": "setup",
    "breach": "security",
    "vulnerability": "security",
    "cve": "security",
    "latency": "performance",
    "slow": "performance",
    "timeout": "performance",
    "region": "residency",
    "gdpr": "compliance",
    "soc2": "compliance",
    "audit": "compliance",
    "deploy": "rollout",
    "release": "rollout",
    "upgrade": "rollout",
}

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "our", "the", "to", "what", "when", "where", "who", "with",
}


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class DeterministicHashingEmbedder:
    """Zero-dependency semantic-lite hashing embedder for reproducible offline CI evals."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vectorize(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]
        if not tokens:
            return vec
        for tok in tokens:
            # Map token + stem/synonym bucket to distributed signed slots
            concepts = [tok]
            stem = tok[:-1] if len(tok) > 4 and tok.endswith("s") else tok
            if stem != tok:
                concepts.append(stem)
            syn = _SYNONYMS.get(tok) or _SYNONYMS.get(stem)
            if syn:
                concepts.append(f"__syn_{syn}")
            for i, item in enumerate(concepts):
                weight = 1.0 if i == 0 else (1.35 if item.startswith("__syn_") else 0.7)
                digest = hashlib.blake2b(item.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vectorize(t) for t in texts]


class OpenAICompatibleEmbedder:
    """Calls any OpenAI-compatible `/v1/embeddings` endpoint (OpenAI, LiteLLM, OmniLLM, vLLM)."""

    def __init__(self, api_base: str, api_key: str, model: str, dim: int = 256, timeout_s: float = 20.0) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.timeout_s = timeout_s

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.api_base}/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "input": texts, "dimensions": self.dim}
        try:
            resp = httpx.post(url, headers=headers, json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()["data"]
            data.sort(key=lambda item: item["index"])
            return [item["embedding"] for item in data]
        except Exception as exc:
            raise RetrievalError(f"Embedding provider call failed: {exc}") from exc


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
