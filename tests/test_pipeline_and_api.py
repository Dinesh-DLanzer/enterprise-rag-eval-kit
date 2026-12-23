"""End-to-end pipeline, fail-loud error handling, isolation, citation, and FastAPI tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from rag_kit.api import app
from rag_kit.embeddings import DeterministicHashingEmbedder
from rag_kit.errors import RetrievalError
from rag_kit.generator import DeterministicExtractiveGenerator, verify_citations
from rag_kit.models import CallerContext, DocumentInput, RetrievedChunk
from rag_kit.pipeline import RagPipeline
from rag_kit.store import InMemoryHybridStore


def _make_pipeline() -> RagPipeline:
    return RagPipeline(
        store=InMemoryHybridStore(),
        embedder=DeterministicHashingEmbedder(dim=256),
        generator=DeterministicExtractiveGenerator(min_score=0.22),
    )


def test_cross_tenant_and_acl_isolation() -> None:
    pipe = _make_pipeline()
    pipe.ingest("acme", DocumentInput(doc_id="hr-doc", title="Exec Salary", content="# Pay\nVP salary is $300k.", allowed_groups=["hr"]))
    pipe.ingest("globex", DocumentInput(doc_id="secret", title="M&A", content="# Deal\nGlobex acquisition price is $185M.", allowed_groups=["public"]))

    # Wrong group inside same tenant
    support_resp = pipe.answer(CallerContext(tenant_id="acme", user_groups=["support"]), "What is VP salary?")
    assert support_resp.abstained is True
    assert support_resp.retrieved == []

    # Correct group inside same tenant
    hr_resp = pipe.answer(CallerContext(tenant_id="acme", user_groups=["hr"]), "What is VP salary?")
    assert hr_resp.abstained is False
    assert hr_resp.citations[0].doc_id == "hr-doc"

    # Cross-tenant denied even with public group
    other_resp = pipe.answer(CallerContext(tenant_id="acme", user_groups=["public", "finance"]), "Globex acquisition price")
    assert other_resp.retrieved == []
    assert other_resp.abstained is True


def test_hallucinated_citation_rejected() -> None:
    retrieved = [
        RetrievedChunk(
            tenant_id="acme",
            doc_id="real-doc",
            chunk_id="real-doc:c000",
            title="Real",
            section="Sec",
            content="Uptime is 99.95%.",
            source_uri="kb://real",
            allowed_groups=["public"],
            score=0.9,
        )
    ]
    valid, invalid = verify_citations("Uptime is 99.95% [real-doc#real-doc:c000] per [fake#fake:c999].", retrieved)
    assert len(valid) == 1
    assert valid[0].doc_id == "real-doc"
    assert invalid == ["fake#fake:c999"]


def test_fail_loud_store_error_returns_503() -> None:
    class BrokenStore:
        def upsert_chunks(self, tenant_id, chunks):
            return 0

        def search_dense(self, ctx, query_embedding, top_k):
            raise RetrievalError("pgvector unavailable")

        def search_sparse(self, ctx, query, top_k):
            raise RetrievalError("postgres unavailable")

    broken = RagPipeline(
        store=BrokenStore(),
        embedder=DeterministicHashingEmbedder(),
        generator=DeterministicExtractiveGenerator(),
    )
    from rag_kit.api import get_pipeline

    app.dependency_overrides[get_pipeline] = lambda: broken
    try:
        client = TestClient(app)
        res = client.post(
            "/v1/query",
            headers={"X-Tenant-Id": "acme", "X-User-Groups": "public"},
            json={"query": "uptime guarantee"},
        )
        assert res.status_code == 503
        body = res.json()
        assert body["success"] is False
        assert body["code"] == "RETRIEVAL_FAILED"
    finally:
        app.dependency_overrides.clear()


def test_api_ingest_query_and_health() -> None:
    client = TestClient(app)
    assert client.get("/health").status_code == 200

    ing = client.post(
        "/v1/ingest",
        headers={"X-Tenant-Id": "tenant-api"},
        json={
            "doc_id": "sla",
            "title": "API SLA",
            "content": "# Availability\nMonthly uptime target is 99.95% for enterprise API traffic.",
            "allowed_groups": ["public"],
        },
    )
    assert ing.status_code == 200
    assert ing.json()["chunks_stored"] == 1

    qry = client.post(
        "/v1/query",
        headers={"X-Tenant-Id": "tenant-api", "X-User-Groups": "public"},
        json={"query": "What is the monthly uptime target?", "mode": "hybrid_rrf_rerank"},
    )
    assert qry.status_code == 200
    data = qry.json()
    assert data["abstained"] is False
    assert data["citations"][0]["doc_id"] == "sla"
