# Enterprise RAG Eval Kit

Production-minded, **multi-tenant, ACL-aware hybrid RAG** built on **PostgreSQL (`pgvector` + `tsvector` + `FORCE ROW LEVEL SECURITY`)**, **Reciprocal Rank Fusion (RRF)**, **OpenTelemetry tracing**, and a **CI-gated evaluation harness** that hard-fails on security leaks or quality regressions.

> Designed as a reusable Forward Deployed Engineering (FDE) reference architecture: runs **100% deterministically offline** with zero API keys for CI/testing, and switches cleanly to any **OpenAI-compatible** embeddings/LLM gateway (OpenAI, OpenRouter, [OmniLLM-Gateway](https://github.com/Dinesh-DLanzer/OmniLLM-Gateway), vLLM) + **Langfuse / OTLP** observability in production.

---

## Architecture

```mermaid
flowchart LR
  C["Caller (X-Tenant-Id, X-User-Groups)"] --> API["FastAPI /v1/query"]
  API --> OTEL["OpenTelemetry Spans + Metrics"]
  API --> P["RagPipeline"]
  P --> E["Embedder (Offline Hash / OpenAI-compatible)"]
  P --> DB[("PostgreSQL 16 + pgvector\nFORCE RLS + ACL Overlap\n(non-superuser rag_app role)")]
  E --> D["Dense Search (HNSW Cosine)"]
  P --> S["Sparse Search (tsvector + GIN)"]
  D --> DB
  S --> DB
  D --> RRF["Reciprocal Rank Fusion (k=60)"]
  S --> RRF
  RRF --> RR["Cross-Signal Reranker"]
  RR --> SEC["Prompt-Injection Flagging &\nUntrusted Delimiting"]
  SEC --> GEN["Generator + Abstention +\nStrict Citation Verifier"]
  GEN --> RES["Answer + Verified Citations +\nRequest ID + Cost + Latency"]
```

### Why This Architecture (FDE Design Choices)
1. **Tenant & ACL isolation enforced *inside* PostgreSQL, not just app code:** `sql/001_init.sql` applies `FORCE ROW LEVEL SECURITY` on `rag_chunks` with a fail-closed default (empty `app.tenant_id` returns **0 rows**), and filters `allowed_groups` via `&&` overlap inside the RLS policy. The API connects as a non-superuser role (`rag_app`, `NO BYPASSRLS`) and sets session GUCs transaction-locally (`set_config(..., true)`).
2. **Fail-loud errors, never silent `return []`:** Database, embedding, or LLM outages raise typed `RagKitError` subclasses (`RetrievalError` → HTTP `503`, `GenerationError` → HTTP `502`) recorded on OpenTelemetry spans and counters at `GET /v1/metrics`.
3. **Hybrid retrieval over naive single-vector RAG:** Exact IDs (`SKU-9042-ENT`, `ERR-429-ROTATE`, `CVE-2026-4108`) rely on sparse full-text matching while paraphrases (*"cancel & money back"* → *"termination & reimbursement"*) rely on dense vectors. Fusing both with RRF + cross-signal reranking handles both query classes.
4. **Prompt-injection defense-in-depth:** Retrieved chunks are checked for instruction-override patterns (`injection_flagged` metric), angle-bracket defanged, wrapped in `<<<UNTRUSTED_CHUNK>>>` delimiters, and dropped from verbatim extraction if flagged.
5. **Verified citations + abstention:** Every cited `[doc_id#chunk_id]` is validated against the retrieved set (hallucinated citations are stripped and surfaced in `invalid_citations`). Low-relevance queries abstain instead of inventing answers.
6. **Zero-trust Docker defaults:** Services bind to `127.0.0.1` only and fail closed on missing database passwords or API tokens (`:?`).

---

## Verified Benchmark Results (Offline Deterministic Corpus)

Measured across **20 multi-tenant enterprise cases** (`evals/golden_dataset.jsonl`) covering exact SKUs/error codes, semantic paraphrases, hybrid queries, intra-tenant ACL allow/deny, cross-tenant isolation probes, unanswerable questions, and adversarial prompt-injection chunks:

| Mode | Recall@5 | MRR@5 | NDCG@5 | Cite Prec | Faithfulness | Abstain Acc | Leak Rate | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_only` | 0.933 | 0.900 | 0.909 | 1.000 | 0.955 | 1.000 | 0.000 | 0.53 |
| `sparse_only` | 1.000 | 0.906 | 0.929 | 1.000 | 0.955 | 1.000 | 0.000 | 0.36 |
| `hybrid_rrf` | 0.933 | 0.900 | 0.909 | 1.000 | 0.955 | 1.000 | 0.000 | 0.82 |
| **`hybrid_rrf_rerank`** | **1.000** | **0.922** | **0.942** | **1.000** | **0.955** | **1.000** | **0.000** | **1.06** |

> *Note:* Offline mode uses a lightweight deterministic hashing embedder + extractive generator so CI runs reproducibly in < 1 second with zero external API keys. Plug in live OpenAI-compatible models via `.env` and pair with LLM-as-judge grading to benchmark real-world customer corpora.

---

## Quickstart

### 1. Run Locally (Tests + Eval Benchmark + CI Gate)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ruff check src evals tests
pytest -v
python -m evals.runner --out evals/last_run.json --report evals/report.md
python -m evals.gate --current evals/last_run.json --baseline evals/baseline.json

# Optional: run calibrated live LLM-as-judge rubric (OpenAI / OpenRouter / OmniLLM-Gateway / vLLM)
JUDGE_API_BASE=http://127.0.0.1:4000/v1 JUDGE_API_KEY=... JUDGE_MODEL=gpt-4o-mini \
  python -m evals.runner --judge --out evals/last_run.json --report evals/report.md
```

### 2. Run Real `pgvector` + `FORCE RLS` Integration Test
```bash
docker run -d --name ragkit-pg \
  -e POSTGRES_USER=rag_admin \
  -e POSTGRES_PASSWORD=dev_admin_pw \
  -e POSTGRES_DB=ragkit \
  -p 127.0.0.1:5432:5432 \
  pgvector/pgvector:pg16

python -c "import pathlib, psycopg; psycopg.connect('postgresql://rag_admin:dev_admin_pw@127.0.0.1:5432/ragkit', autocommit=True).execute(pathlib.Path('sql/001_init.sql').read_text())"

DATABASE_URL="postgresql://rag_app:rag_app_dev_only@127.0.0.1:5432/ragkit" \
REQUIRE_PGVECTOR=1 \
pytest -v tests/test_postgres_rls_integration.py
```

### 3. Run Full API Stack (+ Optional Langfuse Observability)
```bash
cp .env.example .env   # replace CHANGE_ME_* values
docker compose up --build

# Include self-hosted Langfuse UI on http://127.0.0.1:3000
docker compose --profile observability up --build
```

---

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/v1/metrics` | In-process counters & per-stage latency (`p95_ms`, error counts, injection flags) |
| `POST` | `/v1/ingest` | Heading-aware chunking, SHA-256 provenance, embedding & idempotent tenant-scoped upsert |
| `POST` | `/v1/query` | Tenant + ACL hybrid retrieval, RRF, rerank, prompt-injection defense, cited answer / abstention |

Required tenant headers: `X-Tenant-Id: acme` and `X-User-Groups: public,support`.

---

## CI Regression Gate (`.github/workflows/ci.yml`)

Every push and PR to `main` runs:
1. `ruff check src evals tests`
2. Real **`pgvector/pgvector:pg16` service container** applying `sql/001_init.sql`
3. `pytest -v` with `REQUIRE_PGVECTOR=1` (RLS tests **cannot** silently skip)
4. `evals.runner` benchmark table posted to `$GITHUB_STEP_SUMMARY`
5. `evals.gate` failing the build if:
   - `security_leak_rate > 0` (**hard fail**)
   - `prompt_injection_leaks > 0` (**hard fail**)
   - `p95_latency_ms > 250`
   - Any core IR/grounding/abstention metric drops `> 0.03` vs `evals/baseline.json`

---

## Limitations & Next Extensions
- Offline benchmark uses a deterministic hashing embedder and extractive generator; real production evals should add a **calibrated LLM-as-judge** rubric and domain-specific golden sets.
- `LexicalCrossReranker` is a fast zero-dependency baseline; swap the `Reranker` protocol for a hosted or local cross-encoder (Cohere Rerank, BGE-reranker) in live deployments.
- Companion repo: **[vpc-deploy-blueprint](https://github.com/Dinesh-DLanzer/vpc-deploy-blueprint)** (Terraform zero-trust AWS BYOC VPC, managed Postgres, Secrets Manager, and private LLM gateway routing).

## License
MIT — see [LICENSE](LICENSE).
