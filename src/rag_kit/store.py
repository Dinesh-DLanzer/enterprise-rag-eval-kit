"""Multi-tenant, ACL-aware hybrid stores: InMemoryHybridStore (tests/CI) & PostgresHybridStore (pgvector + FORCE RLS)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Protocol

from rag_kit.embeddings import cosine_similarity
from rag_kit.errors import IngestionError, RetrievalError
from rag_kit.models import CallerContext, Chunk, RetrievedChunk
from rag_kit.rrf import tokenize_terms
from rag_kit.security import detect_prompt_injection


class HybridStore(Protocol):
    def upsert_chunks(self, tenant_id: str, chunks: list[Chunk]) -> int: ...

    def search_dense(self, ctx: CallerContext, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]: ...

    def search_sparse(self, ctx: CallerContext, query: str, top_k: int) -> list[RetrievedChunk]: ...


def _has_acl_overlap(chunk_groups: list[str], user_groups: list[str]) -> bool:
    return bool(set(chunk_groups) & set(user_groups))


class InMemoryHybridStore:
    """Reference store mirroring PostgreSQL FORCE RLS + ACL overlap + BM25 + cosine behavior."""

    def __init__(self) -> None:
        self._chunks: dict[tuple[str, str], Chunk] = {}

    def upsert_chunks(self, tenant_id: str, chunks: list[Chunk]) -> int:
        count = 0
        for ch in chunks:
            if ch.tenant_id != tenant_id:
                raise IngestionError("Chunk tenant_id mismatch during upsert.")
            self._chunks[(tenant_id, ch.chunk_id)] = ch
            count += 1
        return count

    def _visible(self, ctx: CallerContext) -> list[Chunk]:
        # Mirrors FORCE ROW LEVEL SECURITY + ACL group overlap predicate inside PostgreSQL
        return [
            ch
            for (tid, _), ch in self._chunks.items()
            if tid == ctx.tenant_id and _has_acl_overlap(ch.allowed_groups, ctx.user_groups)
        ]

    def search_dense(self, ctx: CallerContext, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        visible = self._visible(ctx)
        hits: list[RetrievedChunk] = []
        for ch in visible:
            sim = cosine_similarity(query_embedding, ch.embedding)
            if sim <= 0.0:
                continue
            hits.append(
                RetrievedChunk(
                    tenant_id=ch.tenant_id,
                    doc_id=ch.doc_id,
                    chunk_id=ch.chunk_id,
                    title=ch.title,
                    section=ch.section,
                    content=ch.content,
                    source_uri=ch.source_uri,
                    allowed_groups=ch.allowed_groups,
                    score=round(sim, 6),
                    dense_score=round(sim, 6),
                    injection_flagged=detect_prompt_injection(ch.content),
                )
            )
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:top_k]

    def search_sparse(self, ctx: CallerContext, query: str, top_k: int) -> list[RetrievedChunk]:
        visible = self._visible(ctx)
        q_terms = tokenize_terms(query)
        if not visible or not q_terms:
            return []

        docs_tokens = [tokenize_terms(f"{ch.title} {ch.title} {ch.section} {ch.content}") for ch in visible]
        avgdl = sum(len(t) for t in docs_tokens) / max(1, len(docs_tokens))
        df: Counter[str] = Counter()
        for toks in docs_tokens:
            for t in set(toks):
                df[t] += 1

        k1, b = 1.5, 0.75
        n_docs = len(visible)
        hits: list[RetrievedChunk] = []
        for ch, toks in zip(visible, docs_tokens, strict=True):
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            for qt in set(q_terms):
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                denom = freq + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
                score += idf * (freq * (k1 + 1.0)) / denom
            if score <= 0.0:
                continue
            hits.append(
                RetrievedChunk(
                    tenant_id=ch.tenant_id,
                    doc_id=ch.doc_id,
                    chunk_id=ch.chunk_id,
                    title=ch.title,
                    section=ch.section,
                    content=ch.content,
                    source_uri=ch.source_uri,
                    allowed_groups=ch.allowed_groups,
                    score=round(score, 6),
                    sparse_score=round(score, 6),
                    injection_flagged=detect_prompt_injection(ch.content),
                )
            )
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:top_k]


class PostgresHybridStore:
    """Production PostgreSQL store using pgvector cosine + tsvector BM25-like ranking + FORCE RLS."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def _connect(self) -> Any:
        import psycopg

        return psycopg.connect(self.dsn, autocommit=False)

    @staticmethod
    def _set_session_context(cur: Any, tenant_id: str, groups: list[str] | None = None, bypass_acl: bool = False) -> None:
        # SET LOCAL scopes GUCs strictly to the current transaction — zero leakage across pooled connections!
        cur.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
        cur.execute("SELECT set_config('app.groups', %s, true)", (",".join(groups or []),))
        cur.execute("SELECT set_config('app.bypass_acl', %s, true)", ("true" if bypass_acl else "false",))

    def upsert_chunks(self, tenant_id: str, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        try:
            import json

            with self._connect() as conn, conn.cursor() as cur:
                self._set_session_context(cur, tenant_id, bypass_acl=True)
                for ch in chunks:
                    if ch.tenant_id != tenant_id:
                        raise IngestionError("Chunk tenant_id mismatch during upsert.")
                    emb_literal = "[" + ",".join(f"{x:.8f}" for x in ch.embedding) + "]"
                    cur.execute(
                        """
                        INSERT INTO rag_chunks (
                          tenant_id, doc_id, chunk_id, title, section, content,
                          content_hash, source_uri, allowed_groups, metadata, embedding, updated_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector, NOW())
                        ON CONFLICT (tenant_id, chunk_id) DO UPDATE SET
                          title = EXCLUDED.title,
                          section = EXCLUDED.section,
                          content = EXCLUDED.content,
                          content_hash = EXCLUDED.content_hash,
                          source_uri = EXCLUDED.source_uri,
                          allowed_groups = EXCLUDED.allowed_groups,
                          metadata = EXCLUDED.metadata,
                          embedding = EXCLUDED.embedding,
                          updated_at = NOW()
                        """,
                        (
                            ch.tenant_id,
                            ch.doc_id,
                            ch.chunk_id,
                            ch.title,
                            ch.section,
                            ch.content,
                            ch.content_hash,
                            ch.source_uri,
                            ch.allowed_groups,
                            json.dumps(ch.metadata),
                            emb_literal,
                        ),
                    )
                conn.commit()
            return len(chunks)
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError(f"PostgreSQL upsert failed: {exc}") from exc

    def search_dense(self, ctx: CallerContext, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        emb_literal = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"
        try:
            with self._connect() as conn, conn.cursor() as cur:
                self._set_session_context(cur, ctx.tenant_id, ctx.user_groups)
                # Note: NO manual WHERE tenant_id needed for safety — FORCE RLS enforces tenant + ACL in Postgres!
                cur.execute(
                    """
                    SELECT tenant_id, doc_id, chunk_id, title, section, content, source_uri, allowed_groups,
                           1 - (embedding <=> %s::vector) AS score
                    FROM rag_chunks
                    ORDER BY embedding <=> %s::vector ASC
                    LIMIT %s
                    """,
                    (emb_literal, emb_literal, top_k),
                )
                rows = cur.fetchall()
            return [
                RetrievedChunk(
                    tenant_id=r[0],
                    doc_id=r[1],
                    chunk_id=r[2],
                    title=r[3],
                    section=r[4],
                    content=r[5],
                    source_uri=r[6],
                    allowed_groups=list(r[7]),
                    score=round(float(r[8]), 6),
                    dense_score=round(float(r[8]), 6),
                    injection_flagged=detect_prompt_injection(r[5]),
                )
                for r in rows
                if float(r[8]) > 0.0
            ]
        except Exception as exc:
            raise RetrievalError(f"Dense pgvector search failed: {exc}") from exc

    def search_sparse(self, ctx: CallerContext, query: str, top_k: int) -> list[RetrievedChunk]:
        try:
            with self._connect() as conn, conn.cursor() as cur:
                self._set_session_context(cur, ctx.tenant_id, ctx.user_groups)
                cur.execute(
                    """
                    WITH q AS (SELECT websearch_to_tsquery('english', %s) AS tsq)
                    SELECT c.tenant_id, c.doc_id, c.chunk_id, c.title, c.section, c.content,
                           c.source_uri, c.allowed_groups,
                           ts_rank_cd(c.search_vector, q.tsq) AS score
                    FROM rag_chunks c, q
                    WHERE c.search_vector @@ q.tsq
                    ORDER BY score DESC, c.chunk_id ASC
                    LIMIT %s
                    """,
                    (query, top_k),
                )
                rows = cur.fetchall()
            return [
                RetrievedChunk(
                    tenant_id=r[0],
                    doc_id=r[1],
                    chunk_id=r[2],
                    title=r[3],
                    section=r[4],
                    content=r[5],
                    source_uri=r[6],
                    allowed_groups=list(r[7]),
                    score=round(float(r[8]), 6),
                    sparse_score=round(float(r[8]), 6),
                    injection_flagged=detect_prompt_injection(r[5]),
                )
                for r in rows
            ]
        except Exception as exc:
            raise RetrievalError(f"Sparse full-text search failed: {exc}") from exc
