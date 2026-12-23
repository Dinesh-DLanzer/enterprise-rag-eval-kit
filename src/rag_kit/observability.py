"""OpenTelemetry tracing + optional Langfuse hook + lightweight in-process metrics."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

_INIT_LOCK = threading.Lock()
_TRACER_READY = False


def init_tracing(service_name: str = "enterprise-rag-eval-kit", otlp_endpoint: str = "") -> trace.Tracer:
    global _TRACER_READY
    with _INIT_LOCK:
        if not _TRACER_READY:
            provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
            if otlp_endpoint:
                try:
                    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                        OTLPSpanExporter,
                    )

                    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint)))
                except ImportError:
                    provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
            trace.set_tracer_provider(provider)
            _TRACER_READY = True
    return trace.get_tracer(service_name)


class MetricsRegistry:
    """Thread-safe counter & latency tracker exposed at GET /v1/metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[str, int] = defaultdict(int)
        self.latencies_ms: dict[str, list[float]] = defaultdict(list)

    def inc(self, name: str, value: int = 1) -> None:
        with self._lock:
            self.counters[name] += value

    def observe_ms(self, name: str, ms: float) -> None:
        with self._lock:
            bucket = self.latencies_ms[name]
            bucket.append(ms)
            if len(bucket) > 1000:
                del bucket[:-1000]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            summary: dict[str, dict[str, float]] = {}
            for k, vals in self.latencies_ms.items():
                if not vals:
                    continue
                s = sorted(vals)
                p95_idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
                summary[k] = {
                    "count": len(s),
                    "mean_ms": round(sum(s) / len(s), 2),
                    "p95_ms": round(s[p95_idx], 2),
                }
            return {"counters": dict(self.counters), "latencies": summary}


METRICS = MetricsRegistry()


@contextmanager
def traced_span(name: str, attributes: dict[str, Any] | None = None):
    tracer = trace.get_tracer("enterprise-rag-eval-kit")
    t0 = time.perf_counter()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(k, v if isinstance(v, (bool, int, float, str)) else str(v))
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            METRICS.inc(f"error.{name}")
            raise
        finally:
            METRICS.observe_ms(name, (time.perf_counter() - t0) * 1000.0)
