"""Production FastAPI REST service exposing Text-to-SQL Google Antigravity Agent endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from text_to_sql.agents.orchestrator import TextToSQLAgentService
from text_to_sql.agents.schemas import GuardrailReport, QueryInsightResponse
from text_to_sql.config import Settings
from text_to_sql.db.connector import DatabaseConnector
from text_to_sql.db.metadata_extractor import DatabaseMetadata, MetadataExtractor
from text_to_sql.db.seed_enterprise_db import seed_enterprise_db
from text_to_sql.guardrails.sql_validator import SQLGuardrail
from text_to_sql.rag.context_builder import RAGContextBuilder
from text_to_sql.rag.embeddings import build_embedding_provider
from text_to_sql.rag.vector_store import build_vector_store
from text_to_sql.telemetry.store import TelemetryStore


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    dialect: str | None = Field(default=None)
    backend: str | None = Field(
        default=None,
        description="Optional backend override: 'gemini', 'vertex', 'vllm', or 'offline'.",
    )


class ValidateSQLRequest(BaseModel):
    sql: str = Field(..., min_length=1, max_length=10000)
    dialect: str | None = Field(default=None)


class FeedbackRequest(BaseModel):
    query_id: str = Field(..., min_length=4)
    rating: int = Field(..., description="1 for positive approval, -1 for negative feedback")
    corrected_sql: str | None = Field(default=None)
    notes: str | None = Field(default=None)


class AppContainer:
    """Dependency container holding Google Databases (BigQuery, Cloud SQL pgvector, Firestore), RAG, Guardrails, and Antigravity Agents."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db_path = settings.resolve_path(settings.db_path)
        self.hist_path = settings.resolve_path(settings.historical_queries_path)

        if settings.db_dialect == "sqlite" and not self.db_path.exists():
            seed_enterprise_db(
                db_path=self.db_path,
                historical_queries_path=self.hist_path,
                overwrite=False,
            )

        if settings.db_dialect == "bigquery":
            from text_to_sql.db.bigquery_adapter import (
                BigQueryConnector,
                BigQueryMetadataExtractor,
            )

            if not settings.bigquery_project_id:
                raise ValueError("BIGQUERY_PROJECT_ID must be set when DB_DIALECT=bigquery.")
            self.extractor: Any = BigQueryMetadataExtractor(
                project_id=settings.bigquery_project_id,
                dataset=settings.bigquery_dataset,
                location=settings.bigquery_location,
            )
            self.connector: Any = BigQueryConnector(
                project_id=settings.bigquery_project_id,
                dataset=settings.bigquery_dataset,
                location=settings.bigquery_location,
                max_rows=settings.sql_max_rows,
                maximum_bytes_billed=settings.bigquery_max_bytes_billed,
            )
        else:
            self.extractor = MetadataExtractor(
                dialect=settings.db_dialect,
                db_path=self.db_path,
                database_url=settings.database_url,
            )
            self.connector = DatabaseConnector(
                dialect=settings.db_dialect,
                db_path=self.db_path,
                database_url=settings.database_url,
                max_rows=settings.sql_max_rows,
                timeout_seconds=settings.sql_query_timeout_seconds,
            )

        self.metadata: DatabaseMetadata = self.extractor.extract()

        self.embedder = build_embedding_provider(settings)
        self.vector_store = build_vector_store(settings)
        self.rag_builder = RAGContextBuilder(
            metadata=self.metadata,
            embedder=self.embedder,
            vector_store=self.vector_store,
            historical_queries_path=self.hist_path,
            max_context_tokens=settings.rag_max_context_tokens,
        )
        self.index_stats = self.rag_builder.index_all(clear_existing=True)

        self.guardrail = SQLGuardrail(
            allowed_schema=self.metadata.allowed_tables_and_columns(),
            dialect=settings.db_dialect,
            max_rows=settings.sql_max_rows,
        )

        if settings.telemetry_backend == "firestore":
            from text_to_sql.telemetry.firestore_store import FirestoreTelemetryStore

            self.telemetry: Any = FirestoreTelemetryStore(
                project_id=settings.firestore_project_id or settings.vertex_project_id,
                database=settings.firestore_database,
                collection_name=settings.firestore_collection,
            )
        else:
            self.telemetry = TelemetryStore(
                db_path=settings.resolve_path(settings.telemetry_db_path)
            )

        self.agent_service = TextToSQLAgentService(
            settings=settings,
            rag_builder=self.rag_builder,
            guardrail=self.guardrail,
            connector=self.connector,
            telemetry=self.telemetry,
        )

    def rebuild_index(self) -> dict[str, int]:
        self.metadata = self.extractor.extract()
        self.rag_builder.metadata = self.metadata
        self.guardrail = SQLGuardrail(
            allowed_schema=self.metadata.allowed_tables_and_columns(),
            dialect=self.settings.db_dialect,
            max_rows=self.settings.sql_max_rows,
        )
        self.agent_service.guardrail = self.guardrail
        self.index_stats = self.rag_builder.index_all(clear_existing=True)
        return self.index_stats


def _web_console_path() -> Path:
    return Path(__file__).resolve().parents[3] / "web" / "index.html"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the Production Text-to-SQL FastAPI application."""
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.container = AppContainer(cfg)
        yield

    application = FastAPI(
        title="Production Text-to-SQL AI Agent (Google Antigravity SDK)",
        version="1.0.0",
        description=(
            "Enterprise Text-to-SQL orchestration combining Google Antigravity Agents, "
            "RAG schema slicing, fine-tuned vLLM/Gemini inference, AST read-only SQL guardrails, "
            "and continuous telemetry for LoRA/QLoRA improvement."
        ),
        lifespan=lifespan,
    )

    def _get_container(request: Request) -> AppContainer:
        container: AppContainer | None = getattr(request.app.state, "container", None)
        if container is None:
            container = AppContainer(cfg)
            request.app.state.container = container
        return container

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index_console() -> HTMLResponse:
        html_path = _web_console_path()
        if html_path.exists():
            return HTMLResponse(html_path.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Text-to-SQL Google Antigravity Agent API</h1>")

    @application.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        c = _get_container(request)
        return {
            "status": "ok",
            "configured_backend": c.settings.agent_backend,
            "effective_backend": c.settings.effective_backend(),
            "embedding_model": c.embedder.model_id,
            "vector_store": c.settings.vector_store_backend,
            "dialect": c.settings.db_dialect,
            "indexed_documents": c.vector_store.count(),
        }

    @application.get("/ready")
    async def readiness(request: Request) -> dict[str, Any]:
        c = _get_container(request)
        if c.vector_store.count() == 0 or not c.metadata.tables:
            raise HTTPException(status_code=503, detail="RAG index not ready")
        return {
            "ready": True,
            "tables": len(c.metadata.tables),
            "indexed_documents": c.vector_store.count(),
        }

    @application.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics(request: Request) -> PlainTextResponse:
        c = _get_container(request)
        return PlainTextResponse(
            c.telemetry.render_prometheus_metrics(),
            media_type="text/plain; version=0.0.4",
        )

    @application.get("/v1/schema")
    async def get_schema(request: Request) -> dict[str, Any]:
        c = _get_container(request)
        return c.metadata.to_dict()

    @application.post("/v1/index/rebuild")
    async def rebuild_index(request: Request) -> dict[str, Any]:
        c = _get_container(request)
        stats = c.rebuild_index()
        return {"status": "reindexed", **stats}

    @application.post("/v1/validate", response_model=GuardrailReport)
    async def validate_sql(payload: ValidateSQLRequest, request: Request) -> GuardrailReport:
        c = _get_container(request)
        verdict = c.guardrail.validate(payload.sql, dialect=payload.dialect)
        return GuardrailReport(
            is_safe=verdict.is_safe,
            sanitized_sql=verdict.sanitized_sql,
            dialect=verdict.dialect,
            referenced_tables=verdict.referenced_tables,
            errors=verdict.errors,
            warnings=verdict.warnings,
            limit_injected=verdict.limit_injected,
        )

    @application.post("/v1/query", response_model=QueryInsightResponse)
    async def run_query(payload: QueryRequest, request: Request) -> QueryInsightResponse:
        c = _get_container(request)
        return await c.agent_service.query(
            question=payload.question,
            dialect=payload.dialect,
            backend_override=payload.backend,
        )

    @application.post("/v1/feedback")
    async def submit_feedback(payload: FeedbackRequest, request: Request) -> dict[str, Any]:
        if payload.rating not in (-1, 1):
            raise HTTPException(status_code=422, detail="rating must be 1 or -1")
        c = _get_container(request)
        if payload.corrected_sql:
            verdict = c.guardrail.validate(payload.corrected_sql)
            if not verdict.is_safe:
                raise HTTPException(
                    status_code=400,
                    detail=f"corrected_sql failed read-only guardrail: {verdict.errors}",
                )
        updated = c.telemetry.record_feedback(
            query_id=payload.query_id,
            rating=payload.rating,
            corrected_sql=payload.corrected_sql,
            notes=payload.notes,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="query_id not found")
        return {"status": "recorded", "query_id": payload.query_id, "rating": payload.rating}

    @application.get("/v1/telemetry")
    async def get_telemetry(request: Request, limit: int = 20) -> dict[str, Any]:
        c = _get_container(request)
        return {
            "summary": c.telemetry.summary_metrics(),
            "recent_queries": c.telemetry.list_recent(limit=max(1, min(limit, 100))),
        }

    @application.get("/v1/telemetry/export-finetune", response_class=PlainTextResponse)
    async def export_finetune_dataset(request: Request) -> PlainTextResponse:
        c = _get_container(request)
        jsonl = c.telemetry.export_finetuning_jsonl()
        return PlainTextResponse(jsonl, media_type="application/x-ndjson")

    return application


app = create_app()
