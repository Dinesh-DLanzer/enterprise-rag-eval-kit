"""Information retrieval, grounding, citation, security-leak, and operational metrics."""

from __future__ import annotations

import math

from rag_kit.models import QueryResponse
from rag_kit.rrf import tokenize_terms


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    if not expected_doc_ids:
        return 1.0
    top = set(retrieved_doc_ids[:k])
    return len(top & set(expected_doc_ids)) / len(set(expected_doc_ids))


def mrr_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    if not expected_doc_ids:
        return 1.0
    exp = set(expected_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in exp:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    if not expected_doc_ids:
        return 1.0
    exp = set(expected_doc_ids)
    seen: set[str] = set()
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in exp and doc_id not in seen:
            seen.add(doc_id)
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(exp), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def citation_precision(resp: QueryResponse) -> float:
    total = len(resp.citations) + len(resp.invalid_citations)
    if resp.abstained:
        return 1.0 if len(resp.invalid_citations) == 0 else 0.0
    if total == 0:
        return 0.0
    return len(resp.citations) / total


def token_faithfulness(resp: QueryResponse) -> float:
    """Deterministic groundedness proxy: fraction of answer content terms supported by retrieved text."""
    if resp.abstained:
        return 1.0
    ans_terms = [t for t in tokenize_terms(resp.answer) if ":" not in t and "#" not in t]
    if not ans_terms:
        return 0.0
    ctx_terms = set()
    for ch in resp.retrieved:
        ctx_terms.update(tokenize_terms(f"{ch.title} {ch.section} {ch.content}"))
    supported = sum(1 for t in ans_terms if t in ctx_terms)
    return supported / len(ans_terms)


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return round(s[idx], 3)
