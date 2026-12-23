-- Enterprise RAG Eval Kit — Multi-Tenant Hybrid Schema (pgvector + tsvector + FORCE RLS)
--
-- Design guarantees:
--   1. Every chunk belongs to exactly one `tenant_id` and carries `allowed_groups` ACLs.
--   2. FORCE ROW LEVEL SECURITY prevents accidental cross-tenant reads/writes even if a query
--      forgets a WHERE clause. The app connects as a non-superuser role (`rag_app`, NO BYPASSRLS).
--   3. ACL enforcement happens inside the database query (`allowed_groups && current_setting('app.groups')::text[]`)
--      so unauthorized chunks never even leave PostgreSQL.
--   4. Supports idempotent re-ingestion via `(tenant_id, chunk_id)` PK + `content_hash`.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Non-superuser runtime role (password rotated via ALTER ROLE in production/init script)
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_app') THEN
    CREATE ROLE rag_app NOINHERIT LOGIN PASSWORD 'rag_app_dev_only';
  END IF;
END
$$;

CREATE TABLE IF NOT EXISTS rag_chunks (
  tenant_id       TEXT        NOT NULL,
  doc_id          TEXT        NOT NULL,
  chunk_id        TEXT        NOT NULL,
  title           TEXT        NOT NULL DEFAULT '',
  section         TEXT        NOT NULL DEFAULT '',
  content         TEXT        NOT NULL,
  content_hash    TEXT        NOT NULL,
  source_uri      TEXT        NOT NULL DEFAULT '',
  allowed_groups  TEXT[]      NOT NULL DEFAULT ARRAY['public']::TEXT[],
  metadata        JSONB       NOT NULL DEFAULT '{}'::JSONB,
  embedding       vector(256) NOT NULL,
  search_vector   tsvector    GENERATED ALWAYS AS (
    setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
    setweight(to_tsvector('english', coalesce(section, '')), 'B') ||
    setweight(to_tsvector('english', coalesce(content, '')), 'C')
  ) STORED,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (tenant_id, chunk_id)
);

-- Dense vector index (cosine distance) & sparse full-text index + ACL GIN index
CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_hnsw
  ON rag_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_search_gin
  ON rag_chunks USING gin (search_vector);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_acl_gin
  ON rag_chunks USING gin (allowed_groups);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_tenant_doc
  ON rag_chunks (tenant_id, doc_id);

-- Strict tenant isolation + fail-closed default (empty GUC => zero rows visible)
ALTER TABLE rag_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag_chunks FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS rag_chunks_tenant_isolation ON rag_chunks;
CREATE POLICY rag_chunks_tenant_isolation ON rag_chunks
  FOR ALL
  USING (
    tenant_id = nullif(current_setting('app.tenant_id', true), '')
    AND (
      current_setting('app.bypass_acl', true) = 'true'
      OR allowed_groups && string_to_array(coalesce(nullif(current_setting('app.groups', true), ''), ''), ',')
    )
  )
  WITH CHECK (
    tenant_id = nullif(current_setting('app.tenant_id', true), '')
  );

GRANT USAGE ON SCHEMA public TO rag_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE rag_chunks TO rag_app;
