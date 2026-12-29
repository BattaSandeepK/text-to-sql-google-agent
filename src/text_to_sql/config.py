"""Centralized application settings loaded from environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the Production Text-to-SQL Google Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Agent backend selection
    agent_backend: Literal["gemini", "vertex", "vllm", "offline"] = Field(
        default="gemini",
        description="LLM backend for Google Antigravity Agent.",
    )
    gemini_api_key: str | None = Field(default=None)
    agent_model: str | None = Field(
        default=None,
        description="Optional explicit model identifier; None uses SDK default.",
    )

    # Vertex AI / Gemini Enterprise Agent Platform
    vertex_project_id: str | None = Field(default=None)
    vertex_location: str = Field(default="us-central1")
    vertex_express_api_key: str | None = Field(default=None)

    # Fine-tuned Open-Source LLM (vLLM / Triton OpenAI-compatible server on AKS/GKE)
    vllm_base_url: str = Field(default="http://vllm-sql-service:8000/v1")
    vllm_model_name: str = Field(default="sql-llama3-8b-lora")

    # Embedding & RAG settings
    embedding_backend: Literal["gemini", "local"] = Field(default="local")
    gemini_embedding_model: str = Field(default="gemini-embedding-001")
    embedding_dimensions: int = Field(default=768)

    vector_store_backend: Literal["local", "qdrant"] = Field(default="local")
    qdrant_url: str = Field(default="http://qdrant-service:6333")
    qdrant_collection: str = Field(default="text_to_sql_rag")

    # Database target
    db_dialect: Literal["sqlite", "postgres", "tsql", "bigquery", "mysql"] = Field(
        default="sqlite"
    )
    db_path: str = Field(default="data/enterprise.db")
    database_url: str | None = Field(default=None)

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

    # Storage paths
    telemetry_db_path: str = Field(default="data/telemetry.db")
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

    def effective_backend(self) -> Literal["gemini", "vertex", "vllm", "offline"]:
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
