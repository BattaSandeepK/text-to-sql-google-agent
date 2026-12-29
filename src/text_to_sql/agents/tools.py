"""Custom Google Antigravity SDK tools with stateful ToolContext for RAG, Guardrails, and SQL execution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from google.antigravity import ToolContext

from text_to_sql.db.connector import DatabaseConnector, QueryExecutionResult
from text_to_sql.guardrails.sql_validator import GuardrailVerdict, SQLGuardrail
from text_to_sql.rag.context_builder import PrecisionContext, RAGContextBuilder
from text_to_sql.telemetry.store import TelemetryStore


@dataclass
class RunExecutionState:
    """Captures intermediate artifacts across tool calls for a single query turn."""

    last_context: PrecisionContext | None = None
    last_verdict: GuardrailVerdict | None = None
    last_result: QueryExecutionResult | None = None
    audit_events: list[dict[str, Any]] = field(default_factory=list)


class TextToSQLToolbox:
    """Binds RAG, AST Guardrail, Read-Only DB Execution, and Feedback tools for Antigravity Agents."""

    def __init__(
        self,
        rag_builder: RAGContextBuilder,
        guardrail: SQLGuardrail,
        connector: DatabaseConnector,
        telemetry: TelemetryStore,
        state: RunExecutionState | None = None,
    ) -> None:
        self.rag_builder = rag_builder
        self.guardrail = guardrail
        self.connector = connector
        self.telemetry = telemetry
        self.state = state or RunExecutionState()

    def build_tools(self) -> list[Any]:
        """Return cleanly named standalone callables with clear docstrings for the Antigravity SDK."""
        toolbox = self

        def retrieve_schema_and_examples(
            question: str,
            top_k_tables: int = 5,
            top_k_examples: int = 4,
            ctx: ToolContext | None = None,
        ) -> str:
            """Retrieve relevant database schema DDL slices, FK join paths, and historical few-shot SQL examples.

            Always call this tool FIRST before writing any SQL so that table names,
            columns, foreign keys, and business logic rules are strictly grounded.

            Args:
                question: The user's natural language analytical question.
                top_k_tables: Maximum primary schema tables to retrieve from the vector store.
                top_k_examples: Maximum historical NL-to-SQL few-shot examples to retrieve.
            """
            precision_ctx = toolbox.rag_builder.retrieve(
                question=question,
                top_k_tables=top_k_tables,
                top_k_examples=top_k_examples,
            )
            toolbox.state.last_context = precision_ctx
            if ctx is not None:
                ctx.set_state("retrieved_tables", precision_ctx.retrieved_tables)
                ctx.set_state("dialect", precision_ctx.dialect)

            return precision_ctx.render_prompt_block()

        def validate_sql_query(
            sql: str,
            dialect: str = "sqlite",
            ctx: ToolContext | None = None,
        ) -> str:
            """Validate a candidate SQL query via AST parsing for read-only safety, syntax, and schema grounding.

            Always call this tool before executing SQL. If validation returns errors,
            fix the SQL query and re-validate until is_safe is true.

            Args:
                sql: Candidate SQL query to validate.
                dialect: Target SQL dialect (e.g., 'sqlite', 'postgres', 'bigquery').
            """
            verdict = toolbox.guardrail.validate(sql, dialect=dialect)
            toolbox.state.last_verdict = verdict
            if ctx is not None:
                ctx.set_state("last_sql_safe", verdict.is_safe)
                ctx.set_state("last_sanitized_sql", verdict.sanitized_sql)

            return json.dumps(
                {
                    "is_safe": verdict.is_safe,
                    "sanitized_sql": verdict.sanitized_sql,
                    "referenced_tables": verdict.referenced_tables,
                    "errors": verdict.errors,
                    "warnings": verdict.warnings,
                    "limit_injected": verdict.limit_injected,
                },
                indent=2,
            )

        def execute_readonly_sql(
            sql: str,
            dialect: str = "sqlite",
            ctx: ToolContext | None = None,
        ) -> str:
            """Execute a validated read-only SELECT query against the enterprise database and return JSON rows.

            Every query is independently re-verified by the AST SQLGuardrail before execution.
            DML, DDL, multi-statement payloads, and hallucinated tables are rejected.

            Args:
                sql: Validated read-only SQL query to execute.
                dialect: Target SQL dialect.
            """
            verdict = toolbox.guardrail.validate(sql, dialect=dialect)
            toolbox.state.last_verdict = verdict
            if not verdict.is_safe:
                return json.dumps(
                    {
                        "executed": False,
                        "error": "Blocked by SQL Guardrail",
                        "guardrail_errors": verdict.errors,
                    },
                    indent=2,
                )

            result = toolbox.connector.execute_readonly(verdict.sanitized_sql)
            toolbox.state.last_result = result
            if ctx is not None:
                ctx.set_state("last_row_count", result.row_count)

            return json.dumps(
                {
                    "executed": True,
                    "sanitized_sql": verdict.sanitized_sql,
                    "columns": result.columns,
                    "row_count": result.row_count,
                    "truncated": result.truncated,
                    "execution_ms": result.execution_ms,
                    "rows": result.rows[:50],
                },
                indent=2,
            )

        def record_query_feedback(
            query_id: str,
            rating: int,
            corrected_sql: str = "",
            notes: str = "",
            ctx: ToolContext | None = None,
        ) -> str:
            """Record user feedback (+1 approved or -1 rejected) and optional corrected SQL for LoRA retraining.

            Args:
                query_id: The telemetry query identifier.
                rating: 1 for positive approval, -1 for negative/needs correction.
                corrected_sql: Optional verified SQL correction for fine-tuning datasets.
                notes: Optional analyst notes on business logic.
            """
            updated = toolbox.telemetry.record_feedback(
                query_id=query_id,
                rating=rating,
                corrected_sql=corrected_sql or None,
                notes=notes or None,
            )
            return json.dumps({"updated": updated, "query_id": query_id, "rating": rating})

        return [
            retrieve_schema_and_examples,
            validate_sql_query,
            execute_readonly_sql,
            record_query_feedback,
        ]
