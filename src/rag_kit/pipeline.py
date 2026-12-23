"""End-to-end multi-tenant RAG pipeline with OTel tracing, RRF fusion, reranking, and fail-loud errors."""

from __future__ import annotations

import time
import uuid

from rag_kit.chunking import chunk_document
from rag_kit.config import Settings
from rag_kit.embeddings import DeterministicHashingEmbedder, Embedder, OpenAICompatibleEmbedder
from rag_kit.generator import (
    AnswerGenerator,
    DeterministicExtractiveGenerator,
    OpenAICompatibleGenerator,
)
from rag_kit.models import (
    CallerContext,
    DocumentInput,
    QueryResponse,
    RetrievalMode,
    RetrievedChunk,
)
from rag_kit.observability import METRICS, traced_span
from rag_kit.rrf import LexicalCrossReranker, Reranker, reciprocal_rank_fusion
from rag_kit.store import HybridStore, InMemoryHybridStore, PostgresHybridStore


class RagPipeline:
    def __init__(
        self,
        *,
        store: HybridStore,
        embedder: Embedder,
        generator: AnswerGenerator,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.generator = generator
        self.reranker = reranker or LexicalCrossReranker()
        self.rrf_k = rrf_k

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RagPipeline:
        cfg = settings or Settings.from_env()
        store: HybridStore = PostgresHybridStore(cfg.database_url) if cfg.database_url else InMemoryHybridStore()
        embedder: Embedder = (
            OpenAICompatibleEmbedder(cfg.embedding_api_base, cfg.embedding_api_key, cfg.embedding_model, cfg.embedding_dim)
            if cfg.embedding_api_base and cfg.embedding_api_key
            else DeterministicHashingEmbedder(cfg.embedding_dim)
        )
        generator: AnswerGenerator = (
            OpenAICompatibleGenerator(
                cfg.llm_api_base,
                cfg.llm_api_key,
                cfg.llm_model,
                min_score=cfg.min_relevance_score,
            )
            if cfg.llm_api_base and cfg.llm_api_key
            else DeterministicExtractiveGenerator(min_score=cfg.min_relevance_score)
        )
        return cls(store=store, embedder=embedder, generator=generator, rrf_k=cfg.rrf_k)

    def ingest(self, tenant_id: str, doc: DocumentInput) -> int:
        with traced_span("rag.ingest", {"tenant.id": tenant_id, "doc.id": doc.doc_id}):
            chunks = chunk_document(tenant_id, doc)
            texts = [f"{c.title}\n{c.section}\n{c.content}" for c in chunks]
            embeddings = self.embedder.embed(texts)
            for ch, vec in zip(chunks, embeddings, strict=True):
                ch.embedding = vec
            stored = self.store.upsert_chunks(tenant_id, chunks)
            METRICS.inc("chunks.ingested", stored)
            return stored

    def retrieve(
        self,
        ctx: CallerContext,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rrf_rerank",
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        pool_k = max(top_k * 3, 12)
        with traced_span("rag.retrieve", {"tenant.id": ctx.tenant_id, "rag.mode": mode, "rag.top_k": top_k}):
            if mode == "dense_only":
                q_vec = self.embedder.embed([query])[0]
                with traced_span("rag.retrieve.dense"):
                    return self.store.search_dense(ctx, q_vec, top_k)

            if mode == "sparse_only":
                with traced_span("rag.retrieve.sparse"):
                    return self.store.search_sparse(ctx, query, top_k)

            q_vec = self.embedder.embed([query])[0]
            with traced_span("rag.retrieve.dense"):
                dense_hits = self.store.search_dense(ctx, q_vec, pool_k)
            with traced_span("rag.retrieve.sparse"):
                sparse_hits = self.store.search_sparse(ctx, query, pool_k)
            with traced_span("rag.retrieve.rrf"):
                fused = reciprocal_rank_fusion(
                    dense_hits,
                    sparse_hits,
                    rrf_k=self.rrf_k,
                    top_k=pool_k if mode == "hybrid_rrf_rerank" else top_k,
                )

            if mode == "hybrid_rrf":
                return fused[:top_k]

            with traced_span("rag.rerank"):
                return self.reranker.rerank(query, fused, top_k)

    def answer(
        self,
        ctx: CallerContext,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rrf_rerank",
        top_k: int = 5,
    ) -> QueryResponse:
        request_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        with traced_span(
            "rag.query",
            {"request.id": request_id, "tenant.id": ctx.tenant_id, "rag.mode": mode},
        ):
            chunks = self.retrieve(ctx, query, mode=mode, top_k=top_k)
            with traced_span("rag.generate"):
                gen = self.generator.generate(query, chunks)
            inj_flags = sum(1 for c in chunks if c.injection_flagged)
            if inj_flags:
                METRICS.inc("security.injection_flagged", inj_flags)
            if gen.abstained:
                METRICS.inc("rag.abstained")
            METRICS.inc("rag.queries")
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return QueryResponse(
                request_id=request_id,
                mode=mode,
                answer=gen.answer,
                abstained=gen.abstained,
                citations=gen.citations,
                invalid_citations=gen.invalid_citations,
                retrieved=chunks,
                latency_ms=latency_ms,
                estimated_cost_usd=gen.estimated_cost_usd,
                injection_flags=inj_flags,
            )
