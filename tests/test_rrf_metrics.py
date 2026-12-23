"""Tests for Reciprocal Rank Fusion, reranking, eval metrics, and regression gate."""

from __future__ import annotations

import json
from pathlib import Path

from evals.gate import check_gate
from evals.metrics import mrr_at_k, ndcg_at_k, recall_at_k

from rag_kit.models import RetrievedChunk
from rag_kit.rrf import LexicalCrossReranker, reciprocal_rank_fusion


def _hit(chunk_id: str, score: float, content: str = "sample") -> RetrievedChunk:
    return RetrievedChunk(
        tenant_id="acme",
        doc_id=chunk_id.split(":")[0],
        chunk_id=chunk_id,
        title="Title",
        section="Sec",
        content=content,
        source_uri="kb://x",
        allowed_groups=["public"],
        score=score,
    )


def test_rrf_boosts_items_ranked_high_in_both_lists() -> None:
    dense = [_hit("a:c000", 0.9), _hit("b:c000", 0.8), _hit("c:c000", 0.7)]
    sparse = [_hit("b:c000", 8.0), _hit("d:c000", 6.0), _hit("a:c000", 4.0)]
    fused = reciprocal_rank_fusion(dense, sparse, rrf_k=60, top_k=3)
    assert [h.chunk_id for h in fused[:2]] == ["b:c000", "a:c000"]


def test_lexical_reranker_rewards_exact_sku_match() -> None:
    reranker = LexicalCrossReranker()
    candidates = [
        _hit("generic:c000", 0.6, "Enterprise platform tiers and pricing options."),
        _hit("sku:c000", 0.55, "SKU-9042-ENT grants unlimited seats at $4,500 monthly."),
    ]
    out = reranker.rerank("What is SKU-9042-ENT pricing?", candidates, top_k=2)
    assert out[0].chunk_id == "sku:c000"
    assert out[0].rerank_score is not None


def test_ir_metrics_math() -> None:
    assert recall_at_k(["a", "b", "c"], ["b", "d"], k=3) == 0.5
    assert mrr_at_k(["a", "b", "c"], ["c"], k=3) == 1 / 3
    assert ndcg_at_k(["a", "b"], ["a", "b"], k=2) == 1.0


def test_eval_gate_blocks_security_leak_and_regression(tmp_path: Path) -> None:
    baseline = {
        "primary_mode": "hybrid_rrf_rerank",
        "modes": {
            "hybrid_rrf_rerank": {
                "recall_at_5": 0.95,
                "mrr_at_5": 0.90,
                "ndcg_at_5": 0.90,
                "citation_precision": 1.0,
                "faithfulness": 0.95,
                "abstention_accuracy": 1.0,
                "security_leak_rate": 0.0,
                "prompt_injection_leaks": 0,
                "p95_latency_ms": 10.0,
            }
        },
    }
    bad_run = json.loads(json.dumps(baseline))
    bad_run["modes"]["hybrid_rrf_rerank"]["security_leak_rate"] = 0.05
    bad_run["modes"]["hybrid_rrf_rerank"]["recall_at_5"] = 0.80

    bp = tmp_path / "base.json"
    cp = tmp_path / "cur.json"
    bp.write_text(json.dumps(baseline), encoding="utf-8")
    cp.write_text(json.dumps(bad_run), encoding="utf-8")

    failures = check_gate(cp, bp, max_drop=0.03)
    assert any("SECURITY HARD FAIL" in f for f in failures)
    assert any("REGRESSION FAIL: recall_at_5" in f for f in failures)
