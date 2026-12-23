"""Reciprocal Rank Fusion (RRF) and pluggable reranker."""

from __future__ import annotations

import re
from typing import Protocol

from rag_kit.models import RetrievedChunk

_TERM_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")
_STOP = {"the", "a", "an", "is", "are", "for", "of", "to", "in", "on", "and", "or", "what", "how", "when", "does", "do"}


def tokenize_terms(text: str) -> list[str]:
    return [t for t in _TERM_RE.findall(text.lower()) if t not in _STOP and len(t) > 1]


def reciprocal_rank_fusion(
    dense_hits: list[RetrievedChunk],
    sparse_hits: list[RetrievedChunk],
    *,
    rrf_k: int = 60,
    top_k: int = 5,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse rankings using RRF: sum(w / (k + rank))."""
    by_id: dict[str, RetrievedChunk] = {}
    rrf_scores: dict[str, float] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + dense_weight / (rrf_k + rank)
        existing = by_id.get(hit.chunk_id)
        if existing is None:
            by_id[hit.chunk_id] = hit.model_copy(update={"dense_score": hit.score})
        else:
            existing.dense_score = max(existing.dense_score, hit.score)

    for rank, hit in enumerate(sparse_hits, start=1):
        rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + sparse_weight / (rrf_k + rank)
        existing = by_id.get(hit.chunk_id)
        if existing is None:
            by_id[hit.chunk_id] = hit.model_copy(update={"sparse_score": hit.score})
        else:
            existing.sparse_score = max(existing.sparse_score, hit.score)

    fused: list[RetrievedChunk] = []
    for chunk_id, score in rrf_scores.items():
        item = by_id[chunk_id]
        # Scale slightly into intuitive range while preserving strict RRF ordering
        item.score = round(score * (rrf_k + 1) / (dense_weight + sparse_weight), 6)
        fused.append(item)

    fused.sort(key=lambda c: (-c.score, -(c.dense_score + c.sparse_score), c.chunk_id))
    return fused[:top_k]


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]: ...


class LexicalCrossReranker:
    """Deterministic cross-signal reranker blending RRF, exact phrase/SKU hits, and title/section match."""

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        q_terms = tokenize_terms(query)
        q_set = set(q_terms)
        q_lower = query.lower().strip()
        if not q_set or not chunks:
            return chunks[:top_k]

        scored: list[RetrievedChunk] = []
        for c in chunks:
            body_l = c.content.lower()
            head_l = f"{c.title} {c.section}".lower()
            body_terms = set(tokenize_terms(body_l))
            head_terms = set(tokenize_terms(head_l))

            coverage = len(q_set & body_terms) / len(q_set)
            head_hit = len(q_set & head_terms) / len(q_set)
            exact_id_boost = 0.0
            for t in q_terms:
                if any(ch.isdigit() for ch in t) or "-" in t or "_" in t:
                    if t in body_l or t in head_l:
                        exact_id_boost += 0.25
            phrase_boost = 0.15 if len(q_lower) >= 6 and q_lower in body_l else 0.0
            rerank = round(0.45 * c.score + 0.30 * coverage + 0.15 * head_hit + min(0.35, exact_id_boost) + phrase_boost, 6)
            scored.append(c.model_copy(update={"rerank_score": rerank, "score": rerank}))

        scored.sort(key=lambda x: (-x.score, x.chunk_id))
        return scored[:top_k]
