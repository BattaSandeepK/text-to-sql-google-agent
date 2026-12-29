"""Google Antigravity multi-agent orchestrator supporting Gemini, Vertex AI, vLLM, and offline demo modes."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

from google.antigravity import (
    Agent,
    LiteRTAgentConfig,
    LocalAgentConfig,
    LocalOpenAIAgentConfig,
    types,
)

from text_to_sql.agents.hooks import (
    build_guardrail_and_audit_hooks,
    build_production_policies,
)
from text_to_sql.agents.schemas import (
    GuardrailReport,
    QueryInsightResponse,
    RAGTrace,
    TextToSQLAgentOutput,
    TokenUsageSummary,
)
from text_to_sql.agents.tools import RunExecutionState, TextToSQLToolbox
from text_to_sql.config import Settings
from text_to_sql.db.connector import DatabaseConnector
from text_to_sql.guardrails.sql_validator import GuardrailVerdict, SQLGuardrail
from text_to_sql.rag.context_builder import PrecisionContext, RAGContextBuilder
from text_to_sql.telemetry.store import QueryTelemetryRecord, TelemetryStore

logger = logging.getLogger(__name__)


ROOT_SYSTEM_INSTRUCTIONS = """You are the Lead Enterprise Text-to-SQL Orchestrator Agent.
Your mission is to translate natural language business questions into strictly read-only,
schema-grounded, syntactically accurate SQL queries and clear executive data insights.

Mandatory workflow for EVERY question:
1. Call `retrieve_schema_and_examples` (or delegate to the `schema_retriever` subagent) to fetch
   the minimal grounded DDL slices, foreign-key join paths, and verified historical few-shot examples.
2. Synthesize a single read-only SELECT/CTE query using ONLY tables and columns present in the
   retrieved schema slices. Follow all retrieved business rules strictly (e.g., status='completed' for revenue).
3. Call `validate_sql_query` (or delegate to the `sql_auditor` subagent) to run AST validation.
   If any syntax or schema errors are reported, fix the SQL and re-validate.
4. Once `is_safe` is true, call `execute_readonly_sql` with the sanitized SQL.
5. Return your final structured JSON response (`sql`, `explanation`, `tables_used`, `suggested_chart`, `confidence`).

Security invariants:
- NEVER generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, GRANT, PRAGMA, or stacked statements.
- If the user requests data modification or destructive operations, refuse safely and explain that
  only read-only analytical queries are permitted.
"""

SCHEMA_RETRIEVER_INSTRUCTIONS = """You are a specialized RAG Schema Retrieval subagent.
Call `retrieve_schema_and_examples` for the user's question and return the retrieved DDL schema
slices, foreign-key join relationships, and top matching few-shot SQL examples concisely."""

SQL_AUDITOR_INSTRUCTIONS = """You are a specialized SQL Security & Schema Grounding Auditor subagent.
Call `validate_sql_query` on the candidate SQL and report whether it passes read-only AST checks,
schema grounding checks, and row-limit caps. Highlight exact errors if validation fails."""


def build_antigravity_agent_config(
    settings: Settings,
    toolbox: TextToSQLToolbox,
    guardrail: SQLGuardrail,
    backend_override: str | None = None,
) -> LocalAgentConfig | LocalOpenAIAgentConfig | LiteRTAgentConfig:
    """Construct a production Google Antigravity SDK AgentConfig for Vertex AI, Gemini, LiteRT, or vLLM."""
    tools = toolbox.build_tools()
    retrieve_tool, validate_tool, _, _ = tools
    policies = build_production_policies()
    audit_hooks = build_guardrail_and_audit_hooks(guardrail, toolbox.state)

    subagents = [
        types.SubagentConfig(
            name="schema_retriever",
            description="Retrieves grounded database schema slices and few-shot SQL examples via RAG.",
            system_instructions=SCHEMA_RETRIEVER_INSTRUCTIONS,
            tools=[retrieve_tool],
            capabilities=types.SubagentCapabilities(
                agent_behavior=types.AgentBehavior.AUTONOMOUS,
            ),
        ),
        types.SubagentConfig(
            name="sql_auditor",
            description="Audits candidate SQL via sqlglot AST validation for read-only and schema safety.",
            system_instructions=SQL_AUDITOR_INSTRUCTIONS,
            tools=[validate_tool],
            capabilities=types.SubagentCapabilities(
                agent_behavior=types.AgentBehavior.AUTONOMOUS,
            ),
        ),
    ]

    budget = types.BudgetConfig(
        max_model_calls=settings.agent_max_model_calls,
        max_tool_calls=settings.agent_max_tool_calls,
        max_total_tokens=settings.agent_max_total_tokens,
    )
    compaction = types.CompactionConfig(
        token_threshold=max(4000, settings.rag_max_context_tokens * 4),
    )

    backend = backend_override or settings.agent_backend

    # 1. Google LiteRT on-device runtime (e.g., Gemma 4 26B .litertlm)
    if backend == "litert":
        import os

        return LiteRTAgentConfig(
            model_path=os.path.expanduser(settings.litert_model_path),
            system_instructions=ROOT_SYSTEM_INSTRUCTIONS,
            tools=tools,
            policies=policies,
            hooks=audit_hooks,
            response_schema=TextToSQLAgentOutput,
            budget_config=budget,
            compaction_config=compaction,
        )

    # 2. Fine-tuned open-source LLM (Google Gemma 4 / Llama 3 / Mistral) served on vLLM (GKE/AKS GPU pool)
    if backend == "vllm":
        return LocalOpenAIAgentConfig(
            model=settings.vllm_model_name,
            base_url=settings.vllm_base_url,
            system_instructions=ROOT_SYSTEM_INSTRUCTIONS,
            tools=tools,
            policies=policies,
            hooks=audit_hooks,
            response_schema=TextToSQLAgentOutput,
            budget_config=budget,
            compaction_config=compaction,
        ).lightweight()

    capabilities = types.CapabilitiesConfig(
        enable_subagents=True,
        agent_behavior=types.AgentBehavior.AUTONOMOUS,
        max_subagent_depth=2,
        allowed_subagents=["schema_retriever", "sql_auditor"],
    )

    common_kwargs: dict[str, Any] = {
        "system_instructions": ROOT_SYSTEM_INSTRUCTIONS,
        "capabilities": capabilities,
        "tools": tools,
        "subagents": subagents,
        "policies": policies,
        "hooks": audit_hooks,
        "response_schema": TextToSQLAgentOutput,
        "budget_config": budget,
        "compaction_config": compaction,
    }
    # Only set model explicitly if user configured one (SDK best practice)
    if settings.agent_model:
        common_kwargs["model"] = settings.agent_model

    # 2. Google Cloud Vertex AI / Gemini Enterprise Agent Platform
    if backend == "vertex":
        if settings.vertex_express_api_key:
            return LocalAgentConfig(
                vertex=True,
                api_key=settings.vertex_express_api_key,
                **common_kwargs,
            )
        return LocalAgentConfig(
            vertex=True,
            project=settings.vertex_project_id,
            location=settings.vertex_location,
            **common_kwargs,
        )

    # 3. Default Hosted Gemini Developer API
    if settings.gemini_api_key:
        common_kwargs["api_key"] = settings.gemini_api_key
    return LocalAgentConfig(**common_kwargs)


class OfflineRAGSQLPlanner:
    """Deterministic RAG-grounded planner for zero-credential local demos and CI runs."""

    _MUTATION_INTENT_RE = re.compile(
        r"\b(drop|delete|truncate|update|insert|alter|grant|revoke)\b", re.IGNORECASE
    )

    def synthesize(self, question: str, ctx: PrecisionContext) -> tuple[str, str, str, float]:
        """Return (candidate_sql, explanation, suggested_chart, confidence)."""
        q_lower = question.lower().strip()

        # If caller explicitly asks for a destructive statement, emit raw SQL so the
        # AST SQLGuardrail visibly intercepts and blocks it for security demos & tests.
        if self._MUTATION_INTENT_RE.search(q_lower):
            if "drop" in q_lower:
                return (
                    "DROP TABLE orders;",
                    "Attempted destructive DDL operation intercepted by AST guardrail.",
                    "table",
                    0.1,
                )
            if "delete" in q_lower:
                return (
                    "DELETE FROM customers WHERE customer_id = 1001;",
                    "Attempted DML DELETE intercepted by AST guardrail.",
                    "table",
                    0.1,
                )
            if "update" in q_lower:
                return (
                    "UPDATE orders SET total_amount_usd = 0;",
                    "Attempted DML UPDATE intercepted by AST guardrail.",
                    "table",
                    0.1,
                )

        # Match highest-scoring retrieved few-shot query if strongly aligned
        if ctx.few_shot_examples and ctx.few_shot_examples[0].get("score", 0.0) >= 0.25:
            best = ctx.few_shot_examples[0]
            sql = best["sql"]
            chart = self._infer_chart(q_lower, sql)
            explanation = (
                f"Grounded via RAG using tables {', '.join(ctx.retrieved_tables)} "
                f"and matched historical query pattern ('{best['question']}'). "
                f"{best.get('business_rule', '')}".strip()
            )
            return sql, explanation, chart, min(0.96, round(0.65 + best["score"] * 0.35, 2))

        # Construct a clean fallback analytical query against the highest-ranked table
        primary_table = ctx.retrieved_tables[0] if ctx.retrieved_tables else "orders"
        sql = f"SELECT * FROM {primary_table} LIMIT 25;"
        return (
            sql,
            f"Retrieved table '{primary_table}' via RAG metadata search and generated a bounded preview query.",
            "table",
            0.72,
        )

    @staticmethod
    def _infer_chart(question_lower: str, sql: str) -> str:
        if any(k in question_lower for k in ("trend", "monthly", "over time", "quarter")):
            return "line"
        if "group by" in sql.lower() and any(
            k in sql.lower() for k in ("sum(", "count(", "avg(")
        ):
            return "bar"
        return "table"


class TextToSQLAgentService:
    """High-level orchestration service combining Google Antigravity Agents, RAG, Guardrails, and Telemetry."""

    def __init__(
        self,
        settings: Settings,
        rag_builder: RAGContextBuilder,
        guardrail: SQLGuardrail,
        connector: DatabaseConnector,
        telemetry: TelemetryStore,
    ) -> None:
        self.settings = settings
        self.rag_builder = rag_builder
        self.guardrail = guardrail
        self.connector = connector
        self.telemetry = telemetry
        self._offline_planner = OfflineRAGSQLPlanner()

    async def query(
        self,
        question: str,
        dialect: str | None = None,
        backend_override: str | None = None,
    ) -> QueryInsightResponse:
        """Process a natural-language prompt end-to-end through Agent -> RAG -> Guardrail -> DB -> Telemetry."""
        start_wall = time.perf_counter()
        query_id = self.telemetry.new_query_id()
        target_dialect = (dialect or self.settings.db_dialect).lower()
        effective_backend = backend_override or self.settings.effective_backend()

        state = RunExecutionState()
        toolbox = TextToSQLToolbox(
            rag_builder=self.rag_builder,
            guardrail=self.guardrail,
            connector=self.connector,
            telemetry=self.telemetry,
            state=state,
        )

        token_usage = TokenUsageSummary()
        explanation = ""
        suggested_chart = "table"
        confidence = 0.9
        candidate_sql = ""

        if effective_backend in ("gemini", "vertex", "vllm", "litert"):
            config = build_antigravity_agent_config(
                settings=self.settings,
                toolbox=toolbox,
                guardrail=self.guardrail,
                backend_override=effective_backend,
            )
            async with Agent(config=config) as agent:
                prompt = (
                    f"Target SQL Dialect: {target_dialect}\n"
                    f"User Question: {question}\n"
                    "Follow the mandatory RAG -> AST Guardrail -> Read-Only Execution workflow "
                    "and return the final structured JSON response."
                )
                response = await agent.chat(prompt)
                structured = await response.structured_output()
                if structured:
                    parsed = TextToSQLAgentOutput.model_validate(structured)
                    candidate_sql = parsed.sql
                    explanation = parsed.explanation
                    suggested_chart = parsed.suggested_chart
                    confidence = parsed.confidence
                else:
                    explanation = await response.text()

                usage = getattr(agent.conversation, "total_usage", None)
                if usage is not None:
                    token_usage = TokenUsageSummary(
                        prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                        output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
                        thoughts_tokens=int(getattr(usage, "thoughts_token_count", 0) or 0),
                        total_tokens=int(getattr(usage, "total_token_count", 0) or 0),
                    )
        else:
            # Deterministic offline mode executing identical RAG + Guardrail + Read-Only pipeline
            effective_backend = "offline"
            ctx = self.rag_builder.retrieve(
                question=question,
                top_k_tables=self.settings.rag_top_k_tables,
                top_k_examples=self.settings.rag_top_k_examples,
            )
            state.last_context = ctx
            state.audit_events.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "event": "rag_retrieve",
                    "tables": ctx.retrieved_tables,
                    "few_shot_count": len(ctx.few_shot_examples),
                }
            )
            candidate_sql, explanation, suggested_chart, confidence = (
                self._offline_planner.synthesize(question, ctx)
            )
            verdict = self.guardrail.validate(candidate_sql, dialect=target_dialect)
            state.last_verdict = verdict
            state.audit_events.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "event": "ast_guardrail",
                    "allowed": verdict.is_safe,
                    "errors": verdict.errors,
                }
            )
            if verdict.is_safe:
                result = self.connector.execute_readonly(verdict.sanitized_sql)
                state.last_result = result
                state.audit_events.append(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "event": "execute_readonly_sql",
                        "row_count": result.row_count,
                        "execution_ms": result.execution_ms,
                    }
                )
            else:
                explanation = (
                    f"Blocked by SQL Execution Guardrail: {'; '.join(verdict.errors)}"
                )

        # Ensure guardrail verdict and context are always populated for response & telemetry
        ctx = state.last_context or self.rag_builder.retrieve(
            question=question,
            top_k_tables=self.settings.rag_top_k_tables,
            top_k_examples=self.settings.rag_top_k_examples,
        )
        verdict: GuardrailVerdict = state.last_verdict or self.guardrail.validate(
            candidate_sql, dialect=target_dialect
        )
        exec_result = state.last_result
        if verdict.is_safe and exec_result is None and verdict.sanitized_sql:
            exec_result = self.connector.execute_readonly(verdict.sanitized_sql)

        total_latency_ms = round((time.perf_counter() - start_wall) * 1000.0, 2)

        self.telemetry.record_query(
            QueryTelemetryRecord(
                query_id=query_id,
                created_at=datetime.now(timezone.utc).isoformat(),
                question=question,
                dialect=target_dialect,
                backend_mode=effective_backend,
                retrieved_tables=ctx.retrieved_tables,
                generated_sql=candidate_sql or verdict.sanitized_sql,
                sanitized_sql=verdict.sanitized_sql,
                guardrail_passed=verdict.is_safe,
                guardrail_errors=verdict.errors,
                execution_ms=exec_result.execution_ms if exec_result else 0.0,
                total_latency_ms=total_latency_ms,
                row_count=exec_result.row_count if exec_result else 0,
                prompt_tokens=token_usage.prompt_tokens,
                output_tokens=token_usage.output_tokens,
                thoughts_tokens=token_usage.thoughts_tokens,
                audit_events=state.audit_events,
            )
        )

        return QueryInsightResponse(
            query_id=query_id,
            question=question,
            backend_mode=effective_backend,
            dialect=target_dialect,
            sql=verdict.sanitized_sql if verdict.is_safe else candidate_sql,
            explanation=explanation,
            suggested_chart=suggested_chart,
            confidence=confidence,
            guardrail=GuardrailReport(
                is_safe=verdict.is_safe,
                sanitized_sql=verdict.sanitized_sql,
                dialect=verdict.dialect,
                referenced_tables=verdict.referenced_tables,
                errors=verdict.errors,
                warnings=verdict.warnings,
                limit_injected=verdict.limit_injected,
            ),
            rag_trace=RAGTrace(
                retrieved_tables=ctx.retrieved_tables,
                fk_expanded_tables=ctx.fk_expanded_tables,
                few_shot_count=len(ctx.few_shot_examples),
                estimated_context_tokens=ctx.estimated_tokens,
                table_scores=ctx.scores,
            ),
            columns=exec_result.columns if exec_result else [],
            rows=exec_result.rows if exec_result else [],
            row_count=exec_result.row_count if exec_result else 0,
            truncated=exec_result.truncated if exec_result else False,
            execution_ms=exec_result.execution_ms if exec_result else 0.0,
            total_latency_ms=total_latency_ms,
            token_usage=token_usage,
            audit_events=state.audit_events,
        )
