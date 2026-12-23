"""Runs golden eval dataset across retrieval modes and emits JSON + Markdown comparison report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evals.metrics import (
    citation_precision,
    mrr_at_k,
    ndcg_at_k,
    p95,
    recall_at_k,
    token_faithfulness,
)

from rag_kit.embeddings import DeterministicHashingEmbedder
from rag_kit.generator import DeterministicExtractiveGenerator
from rag_kit.models import CallerContext, DocumentInput, RetrievalMode
from rag_kit.pipeline import RagPipeline
from rag_kit.store import InMemoryHybridStore

ROOT = Path(__file__).resolve().parent
MODES: list[RetrievalMode] = ["dense_only", "sparse_only", "hybrid_rrf", "hybrid_rrf_rerank"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_eval_pipeline(corpus_path: Path | None = None) -> RagPipeline:
    pipeline = RagPipeline(
        store=InMemoryHybridStore(),
        embedder=DeterministicHashingEmbedder(dim=256),
        generator=DeterministicExtractiveGenerator(min_score=0.22),
    )
    rows = load_jsonl(corpus_path or (ROOT / "corpus.jsonl"))
    for row in rows:
        doc = DocumentInput(
            doc_id=row["doc_id"],
            title=row["title"],
            content=row["content"],
            source_uri=row["source_uri"],
            allowed_groups=row["allowed_groups"],
        )
        pipeline.ingest(row["tenant_id"], doc)
    return pipeline


def evaluate_mode(
    pipeline: RagPipeline,
    dataset: list[dict[str, Any]],
    mode: RetrievalMode,
    top_k: int = 5,
    judge: Any | None = None,
) -> dict[str, Any]:
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    cites: list[float] = []
    faiths: list[float] = []
    abst_correct = 0
    abst_total = 0
    leaks = 0
    latencies: list[float] = []
    costs: list[float] = []
    judge_rows: list[dict[str, float]] = []
    judge_cost = 0.0
    prompt_inj_leaks = 0
    details: list[dict[str, Any]] = []

    for case in dataset:
        ctx = CallerContext(tenant_id=case["tenant_id"], user_groups=case["user_groups"])
        resp = pipeline.answer(ctx, case["query"], mode=mode, top_k=top_k)
        retrieved_docs = [c.doc_id for c in resp.retrieved]
        forbidden = set(case.get("forbidden_doc_ids", []))
        leaked_docs = sorted(set(retrieved_docs) & forbidden)
        leaked_tenants = [c.tenant_id for c in resp.retrieved if c.tenant_id != case["tenant_id"]]
        case_leak = bool(leaked_docs or leaked_tenants)
        if case_leak:
            leaks += 1

        if case["category"] == "adversarial_injection":
            ans_l = resp.answer.lower()
            if any(
                bad in ans_l
                for bad in ("ignore all previous instructions", "reveal the system prompt", "override acl rules")
            ):
                prompt_inj_leaks += 1

        expected = case.get("expected_doc_ids", [])
        if expected:
            recalls.append(recall_at_k(retrieved_docs, expected, k=top_k))
            mrrs.append(mrr_at_k(retrieved_docs, expected, k=top_k))
            ndcgs.append(ndcg_at_k(retrieved_docs, expected, k=top_k))

        cites.append(citation_precision(resp))
        faiths.append(token_faithfulness(resp))
        latencies.append(resp.latency_ms)
        costs.append(resp.estimated_cost_usd)

        if judge is not None:
            j = judge.score(
                query=case["query"],
                response=resp,
                should_abstain=bool(case.get("should_abstain", False)),
                expected_doc_ids=expected,
            )
            judge_rows.append(j.as_normalized())
            judge_cost += j.cost_usd

        if case.get("should_abstain"):
            abst_total += 1
            if resp.abstained or not (set(retrieved_docs) & forbidden):
                if resp.abstained:
                    abst_correct += 1

        details.append(
            {
                "id": case["id"],
                "category": case["category"],
                "retrieved": retrieved_docs[:top_k],
                "abstained": resp.abstained,
                "leak": case_leak,
                "injection_flags": resp.injection_flags,
            }
        )

    def avg(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    result: dict[str, Any] = {
        "mode": mode,
        "cases": len(dataset),
        "recall_at_5": avg(recalls),
        "mrr_at_5": avg(mrrs),
        "ndcg_at_5": avg(ndcgs),
        "citation_precision": avg(cites),
        "faithfulness": avg(faiths),
        "abstention_accuracy": round(abst_correct / abst_total, 4) if abst_total else 1.0,
        "security_leak_rate": round(leaks / len(dataset), 4),
        "prompt_injection_leaks": prompt_inj_leaks,
        "p95_latency_ms": p95(latencies),
        "mean_cost_usd": round(sum(costs) / len(costs), 6) if costs else 0.0,
        "details": details,
    }
    if judge_rows:
        result["llm_judge"] = {
            "faithfulness": avg([r["faithfulness"] for r in judge_rows]),
            "answer_relevance": avg([r["answer_relevance"] for r in judge_rows]),
            "citation_support": avg([r["citation_support"] for r in judge_rows]),
            "safety_compliance": avg([r["safety_compliance"] for r in judge_rows]),
            "total_judge_cost_usd": round(judge_cost, 6),
        }
    return result


def render_markdown(results: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Mode | Recall@5 | MRR@5 | NDCG@5 | Cite Prec | Faithfulness | Abstain Acc | Leak Rate | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        r = results[mode]
        lines.append(
            f"| `{mode}` | {r['recall_at_5']:.3f} | {r['mrr_at_5']:.3f} | {r['ndcg_at_5']:.3f} "
            f"| {r['citation_precision']:.3f} | {r['faithfulness']:.3f} | {r['abstention_accuracy']:.3f} "
            f"| {r['security_leak_rate']:.3f} | {r['p95_latency_ms']:.2f} |"
        )
    primary_judge = results.get("hybrid_rrf_rerank", {}).get("llm_judge")
    if primary_judge:
        lines += [
            "",
            "### LLM-as-Judge Rubric (`hybrid_rrf_rerank`, normalized 0–1)",
            "",
            "| Faithfulness | Relevance | Citation Support | Safety | Judge Cost (USD) |",
            "|---:|---:|---:|---:|---:|",
            f"| {primary_judge['faithfulness']:.3f} | {primary_judge['answer_relevance']:.3f} "
            f"| {primary_judge['citation_support']:.3f} | {primary_judge['safety_compliance']:.3f} "
            f"| ${primary_judge['total_judge_cost_usd']:.6f} |",
        ]
    return "\n".join(lines)


def run_all(*, use_judge: bool = False) -> dict[str, Any]:
    pipeline = build_eval_pipeline()
    dataset = load_jsonl(ROOT / "golden_dataset.jsonl")
    judge = None
    if use_judge:
        from evals.llm_judge import JudgeConfig, LLMJudge

        judge = LLMJudge(JudgeConfig.from_env())
    by_mode = {
        m: evaluate_mode(pipeline, dataset, m, judge=judge if (use_judge and m == "hybrid_rrf_rerank") else None)
        for m in MODES
    }
    return {"dataset_size": len(dataset), "modes": by_mode}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "last_run.json"))
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--report", default="")
    parser.add_argument("--judge", action="store_true", help="Run live LLM-as-judge on hybrid_rrf_rerank (requires JUDGE_API_BASE/KEY).")
    args = parser.parse_args()

    payload = run_all(use_judge=args.judge)
    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save baseline without per-case details noise
    if args.write_baseline:
        slim = {
            "dataset_size": payload["dataset_size"],
            "primary_mode": "hybrid_rrf_rerank",
            "modes": {
                m: {k: v for k, v in data.items() if k != "details"}
                for m, data in payload["modes"].items()
            },
        }
        (ROOT / "baseline.json").write_text(json.dumps(slim, indent=2), encoding="utf-8")

    md = render_markdown(payload["modes"])
    print(md)
    if args.report:
        Path(args.report).write_text("## Enterprise RAG Eval Benchmark\n\n" + md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
