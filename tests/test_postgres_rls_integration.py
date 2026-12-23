"""Integration tests against real PostgreSQL + pgvector + FORCE ROW LEVEL SECURITY.

Run with:
  DATABASE_URL=postgresql://rag_app:rag_app_dev_only@127.0.0.1:5432/ragkit \
  REQUIRE_PGVECTOR=1 pytest tests/test_postgres_rls_integration.py

When REQUIRE_PGVECTOR=1 (always set in CI), missing DATABASE_URL fails loudly instead of skipping.
"""

from __future__ import annotations

import os

import pytest

from rag_kit.embeddings import DeterministicHashingEmbedder
from rag_kit.generator import DeterministicExtractiveGenerator
from rag_kit.models import CallerContext, DocumentInput
from rag_kit.pipeline import RagPipeline
from rag_kit.store import PostgresHybridStore

DSN = os.getenv("DATABASE_URL", "").strip()
REQUIRE_PG = os.getenv("REQUIRE_PGVECTOR", "").strip() == "1"


def test_postgres_pgvector_hybrid_and_force_rls() -> None:
    if not DSN:
        if REQUIRE_PG:
            pytest.fail("REQUIRE_PGVECTOR=1 but DATABASE_URL is not set — RLS integration test must not skip.")
        pytest.skip("Set DATABASE_URL to run real pgvector + FORCE RLS integration tests.")

    store = PostgresHybridStore(DSN)
    pipe = RagPipeline(
        store=store,
        embedder=DeterministicHashingEmbedder(dim=256),
        generator=DeterministicExtractiveGenerator(min_score=0.15),
    )

    pipe.ingest(
        "pg_acme",
        DocumentInput(
            doc_id="pg-hr",
            title="Executive Compensation",
            content="# Bands\nVP Engineering base compensation is $280,000 annually.",
            allowed_groups=["hr"],
        ),
    )
    pipe.ingest(
        "pg_acme",
        DocumentInput(
            doc_id="pg-pub",
            title="Support SLA",
            content="# Uptime\nError code ERR-429-ROTATE triggers automatic pool key rotation.",
            allowed_groups=["public", "support"],
        ),
    )
    pipe.ingest(
        "pg_globex",
        DocumentInput(
            doc_id="pg-globex-secret",
            title="Project Helios",
            content="# Valuation\nHELIOS-ALPHA acquisition valuation is $185M.",
            allowed_groups=["public", "hr"],
        ),
    )

    # 1. Cross-tenant isolation enforced by PostgreSQL FORCE RLS
    cross = pipe.retrieve(CallerContext(tenant_id="pg_acme", user_groups=["public", "hr"]), "HELIOS-ALPHA acquisition valuation", mode="hybrid_rrf_rerank")
    assert all(c.tenant_id == "pg_acme" for c in cross)
    assert all(c.doc_id != "pg-globex-secret" for c in cross)

    # 2. Intra-tenant ACL enforced inside PostgreSQL RLS policy
    denied = pipe.retrieve(CallerContext(tenant_id="pg_acme", user_groups=["support"]), "VP Engineering base compensation", mode="hybrid_rrf_rerank")
    assert all(c.doc_id != "pg-hr" for c in denied)

    allowed = pipe.retrieve(CallerContext(tenant_id="pg_acme", user_groups=["hr"]), "VP Engineering base compensation", mode="hybrid_rrf_rerank")
    assert any(c.doc_id == "pg-hr" for c in allowed)

    # 3. Real dense + sparse hybrid fusion hits exact error code
    exact = pipe.retrieve(CallerContext(tenant_id="pg_acme", user_groups=["support"]), "ERR-429-ROTATE", mode="hybrid_rrf_rerank")
    assert exact and exact[0].doc_id == "pg-pub"

    # 4. Fail-closed default: querying without GUC sees zero rows (proves FORCE RLS, not app WHERE clause!)
    import psycopg

    with psycopg.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM rag_chunks")
        assert cur.fetchone()[0] == 0
