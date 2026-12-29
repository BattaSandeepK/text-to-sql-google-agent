"""Centralized application settings for Google Agents, Google Databases, and Google Models."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the Google-Powered Production Text-to-SQL AI Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Google Agent & Model backend selection
    agent_backend: Literal["gemini", "vertex", "vllm", "litert", "offline"] = Field(
        default="vertex",
        description="Google Agent backend: vertex (Vertex AI), gemini, vllm (Gemma 4 GPU), litert (on-device Gemma 4), or offline.",
    )
    gemini_api_key: str | None = Field(default=None)
    agent_model: str | None = Field(
        default=None,
        description="Optional explicit Gemini model override; None uses Google Antigravity SDK default.",
    )

    # Google Cloud Vertex AI / Gemini Enterprise Agent Platform
    vertex_project_id: str | None = Field(default=None)
    vertex_location: str = Field(default="us-central1")
    vertex_express_api_key: str | None = Field(default=None)

    # Google LiteRT On-Device Gemma 4 runtime
    litert_model_path: str = Field(
        default="~/.litert-lm/models/gemma4-26b/model.litertlm"
    )

    # Fine-tuned Google Gemma 4 (or Llama 3 / Mistral) served on GKE/AKS vLLM GPU node pool
    vllm_base_url: str = Field(default="http://vllm-gemma4-service:8000/v1")
    vllm_model_name: str = Field(default="sql-gemma4-26b-lora")

    # Optional Layer-2 Google Gemini Decision 2 semantic guardrail
    enable_gemini_decision_guard: bool = Field(default=False)
    gemini_decision_risk_threshold: float = Field(default=0.70, ge=0.0, le=1.0)

    # Google Embeddings & Vector Store (AlloyDB / Cloud SQL pgvector, Qdrant, or Local)
    embedding_backend: Literal["gemini", "local"] = Field(default="local")
    gemini_embedding_model: str = Field(default="gemini-embedding-001")
    embedding_dimensions: int = Field(default=768)

    vector_store_backend: Literal["pgvector", "qdrant", "local"] = Field(default="local")
    pgvector_database_url: str | None = Field(default=None)
    pgvector_table_name: str = Field(default="text_to_sql_rag_vectors")
    qdrant_url: str = Field(default="http://qdrant-service:6333")
    qdrant_collection: str = Field(default="text_to_sql_rag")

    # Target Google / Enterprise Database (BigQuery, Cloud SQL Postgres, SQLite)
    db_dialect: Literal["bigquery", "postgres", "sqlite", "tsql", "mysql"] = Field(
        default="sqlite"
    )
    db_path: str = Field(default="data/enterprise.db")
    database_url: str | None = Field(default=None)

    # Google BigQuery settings (when DB_DIALECT=bigquery)
    bigquery_project_id: str | None = Field(default=None)
    bigquery_dataset: str = Field(default="enterprise_analytics")
    bigquery_location: str = Field(default="US")
    bigquery_max_bytes_billed: int = Field(default=1_000_000_000, ge=1_000_000)

    # Telemetry & Continuous Feedback Store (Cloud Firestore Enterprise or local SQLite)
    telemetry_backend: Literal["firestore", "sqlite"] = Field(default="sqlite")
    firestore_project_id: str | None = Field(default=None)
    firestore_database: str = Field(default="(default)")
    firestore_collection: str = Field(default="text_to_sql_telemetry")
    telemetry_db_path: str = Field(default="data/telemetry.db")

    # Guardrails & RAG budgets
    sql_max_rows: int = Field(default=500, ge=1, le=10000)
    sql_query_timeout_seconds: int = Field(default=15, ge=1, le=120)
    rag_top_k_tables: int = Field(default=5, ge=1, le=20)
    rag_top_k_examples: int = Field(default=4, ge=0, le=15)
    rag_max_context_tokens: int = Field(default=3200, ge=500, le=32000)

    # Agent operational budgets
    agent_max_model_calls: int = Field(default=8, ge=1, le=30)
    agent_max_tool_calls: int = Field(default=12, ge=1, le=50)
    agent_max_total_tokens: int = Field(default=60000, ge=2000)

    # Local artifact paths
    vector_index_path: str = Field(default="data/vector_index.json")
    historical_queries_path: str = Field(default="data/historical_queries.json")

    # Server
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8080)
    log_level: str = Field(default="INFO")

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve relative paths cleanly from the project working directory."""
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return Path.cwd() / path

    def effective_backend(self) -> Literal["gemini", "vertex", "vllm", "litert", "offline"]:
        """Return active backend, falling back safely to offline if credentials are unset."""
        if self.agent_backend == "gemini" and not self.gemini_api_key:
            return "offline"
        if (
            self.agent_backend == "vertex"
            and not self.vertex_express_api_key
            and not self.vertex_project_id
        ):
            return "offline"
        return self.agent_backend
