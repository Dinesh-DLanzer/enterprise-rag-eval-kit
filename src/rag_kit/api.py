"""FastAPI service exposing multi-tenant ingest, hybrid query, health, and metrics."""

from __future__ import annotations

import hmac

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag_kit.config import Settings
from rag_kit.errors import RagKitError
from rag_kit.models import CallerContext, DocumentInput, QueryResponse, RetrievalMode
from rag_kit.observability import METRICS, init_tracing
from rag_kit.pipeline import RagPipeline

_SETTINGS = Settings.from_env()
init_tracing(_SETTINGS.otel_service_name, _SETTINGS.otel_exporter_otlp_endpoint)

app = FastAPI(title="Enterprise RAG Eval Kit", version="0.1.0")
_PIPELINE = RagPipeline.from_settings(_SETTINGS)


def get_pipeline() -> RagPipeline:
    return _PIPELINE


def verify_auth(authorization: str | None = Header(default=None)) -> None:
    if not _SETTINGS.api_bearer_token:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token.")
    token = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(token, _SETTINGS.api_bearer_token):
        raise HTTPException(status_code=403, detail="Invalid bearer token.")


def extract_caller_context(
    x_tenant_id: str = Header(..., alias="X-Tenant-Id"),
    x_user_groups: str = Header(default="public", alias="X-User-Groups"),
) -> CallerContext:
    groups = [g.strip() for g in x_user_groups.split(",") if g.strip()]
    return CallerContext(tenant_id=x_tenant_id, user_groups=groups or ["public"])


@app.exception_handler(RagKitError)
async def handle_rag_error(_, exc: RagKitError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": exc.message, "code": exc.code, "details": exc.details},
    )


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode = "hybrid_rrf_rerank"
    top_k: int = Field(default=5, ge=1, le=20)


class IngestResponse(BaseModel):
    success: bool
    doc_id: str
    chunks_stored: int


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": _SETTINGS.otel_service_name}


@app.get("/v1/metrics")
def metrics(_: None = Depends(verify_auth)) -> dict:
    return METRICS.snapshot()


@app.post("/v1/ingest", response_model=IngestResponse)
def ingest(
    doc: DocumentInput,
    ctx: CallerContext = Depends(extract_caller_context),
    _: None = Depends(verify_auth),
    pipeline: RagPipeline = Depends(get_pipeline),
) -> IngestResponse:
    count = pipeline.ingest(ctx.tenant_id, doc)
    return IngestResponse(success=True, doc_id=doc.doc_id, chunks_stored=count)


@app.post("/v1/query", response_model=QueryResponse)
def query(
    req: QueryRequest,
    ctx: CallerContext = Depends(extract_caller_context),
    _: None = Depends(verify_auth),
    pipeline: RagPipeline = Depends(get_pipeline),
) -> QueryResponse:
    return pipeline.answer(ctx, req.query, mode=req.mode, top_k=req.top_k)
