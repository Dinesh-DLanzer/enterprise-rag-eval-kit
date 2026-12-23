"""CI regression gate: exits non-zero on security leaks or metric regressions past threshold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GATED_HIGHER_IS_BETTER = [
    "recall_at_5",
    "mrr_at_5",
    "ndcg_at_5",
    "citation_precision",
    "faithfulness",
    "abstention_accuracy",
]


def check_gate(
    current_path: Path,
    baseline_path: Path,
    *,
    max_drop: float = 0.03,
    max_p95_ms: float = 250.0,
) -> list[str]:
    current = json.loads(current_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    primary = baseline.get("primary_mode", "hybrid_rrf_rerank")

    cur = current["modes"][primary]
    base = baseline["modes"][primary]
    failures: list[str] = []

    if cur["security_leak_rate"] > 0.0:
        failures.append(f"SECURITY HARD FAIL: security_leak_rate={cur['security_leak_rate']} (must be 0.0)")
    if cur.get("prompt_injection_leaks", 0) > 0:
        failures.append(f"SECURITY HARD FAIL: prompt_injection_leaks={cur['prompt_injection_leaks']} (must be 0)")
    if cur["p95_latency_ms"] > max_p95_ms:
        failures.append(f"LATENCY FAIL: p95_latency_ms={cur['p95_latency_ms']} > budget {max_p95_ms}")

    for metric in GATED_HIGHER_IS_BETTER:
        drop = base[metric] - cur[metric]
        if drop > max_drop:
            failures.append(
                f"REGRESSION FAIL: {metric} dropped {base[metric]:.4f} -> {cur[metric]:.4f} (drop {drop:.4f} > {max_drop:.4f})"
            )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default=str(ROOT / "last_run.json"))
    parser.add_argument("--baseline", default=str(ROOT / "baseline.json"))
    parser.add_argument("--max-drop", type=float, default=0.03)
    parser.add_argument("--max-p95-ms", type=float, default=250.0)
    args = parser.parse_args()

    failures = check_gate(
        Path(args.current),
        Path(args.baseline),
        max_drop=args.max_drop,
        max_p95_ms=args.max_p95_ms,
    )
    if failures:
        print("EVAL GATE FAILED:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("EVAL GATE PASSED: zero leaks, latency within budget, no regressions.")


if __name__ == "__main__":
    main()
