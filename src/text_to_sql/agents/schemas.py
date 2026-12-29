"""Pydantic structured-output schemas for Google Antigravity Text-to-SQL agents."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TextToSQLAgentOutput(BaseModel):
    """Structured JSON schema enforced on the Google Antigravity Orchestrator Agent."""

    sql: str = Field(
        description="The final validated read-only SQL query executed against the database."
    )
    explanation: str = Field(
        description="Concise executive summary explaining the SQL logic and key data insights."
    )
    tables_used: list[str] = Field(
        default_factory=list,
        description="List of physical database tables queried.",
    )
    suggested_chart: str = Field(
        default="table",
        description="Recommended visualization type: 'table', 'bar', 'line', or 'kpi'.",
    )
    confidence: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0 and 1 that the SQL answers the prompt.",
    )


class GuardrailReport(BaseModel):
    is_safe: bool
    sanitized_sql: str
    dialect: str
    referenced_tables: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limit_injected: bool = False


class RAGTrace(BaseModel):
    retrieved_tables: list[str] = Field(default_factory=list)
    fk_expanded_tables: list[str] = Field(default_factory=list)
    few_shot_count: int = 0
    estimated_context_tokens: int = 0
    table_scores: dict[str, float] = Field(default_factory=dict)


class TokenUsageSummary(BaseModel):
    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0


class QueryInsightResponse(BaseModel):
    """Full structured API payload returned by the Text-to-SQL orchestration endpoint."""

    query_id: str
    question: str
    backend_mode: str
    dialect: str
    sql: str
    explanation: str
    suggested_chart: str
    confidence: float
    guardrail: GuardrailReport
    rag_trace: RAGTrace
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_ms: float = 0.0
    total_latency_ms: float = 0.0
    token_usage: TokenUsageSummary = Field(default_factory=TokenUsageSummary)
    audit_events: list[dict[str, Any]] = Field(default_factory=list)
