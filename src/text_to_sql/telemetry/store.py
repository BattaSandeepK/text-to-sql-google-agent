"""SQLite-backed telemetry ledger, Prometheus metrics, and QLoRA fine-tuning JSONL exporter."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class QueryTelemetryRecord:
    query_id: str
    created_at: str
    question: str
    dialect: str
    backend_mode: str
    retrieved_tables: list[str]
    generated_sql: str
    sanitized_sql: str
    guardrail_passed: bool
    guardrail_errors: list[str]
    execution_ms: float
    total_latency_ms: float
    row_count: int
    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    user_rating: int | None = None  # +1 (approved) or -1 (rejected/corrected)
    corrected_sql: str | None = None
    feedback_notes: str | None = None
    audit_events: list[dict[str, Any]] = field(default_factory=list)


class TelemetryStore:
    """Persists query telemetry, guardrail audits, and feedback for continuous fine-tuning."""

    def __init__(self, db_path: str | Path = "data/telemetry.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_telemetry (
                    query_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    dialect TEXT NOT NULL,
                    backend_mode TEXT NOT NULL,
                    retrieved_tables_json TEXT NOT NULL,
                    generated_sql TEXT NOT NULL,
                    sanitized_sql TEXT NOT NULL,
                    guardrail_passed INTEGER NOT NULL,
                    guardrail_errors_json TEXT NOT NULL,
                    execution_ms REAL NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    row_count INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    thoughts_tokens INTEGER NOT NULL DEFAULT 0,
                    user_rating INTEGER,
                    corrected_sql TEXT,
                    feedback_notes TEXT,
                    audit_events_json TEXT NOT NULL DEFAULT '[]'
                );
                """
            )
            conn.commit()

    def new_query_id(self) -> str:
        return f"qry_{uuid.uuid4().hex[:12]}"

    def record_query(self, rec: QueryTelemetryRecord) -> str:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO query_telemetry (
                    query_id, created_at, question, dialect, backend_mode,
                    retrieved_tables_json, generated_sql, sanitized_sql,
                    guardrail_passed, guardrail_errors_json, execution_ms,
                    total_latency_ms, row_count, prompt_tokens, output_tokens,
                    thoughts_tokens, user_rating, corrected_sql, feedback_notes,
                    audit_events_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    rec.query_id,
                    rec.created_at or datetime.now(timezone.utc).isoformat(),
                    rec.question,
                    rec.dialect,
                    rec.backend_mode,
                    json.dumps(rec.retrieved_tables),
                    rec.generated_sql,
                    rec.sanitized_sql,
                    1 if rec.guardrail_passed else 0,
                    json.dumps(rec.guardrail_errors),
                    rec.execution_ms,
                    rec.total_latency_ms,
                    rec.row_count,
                    rec.prompt_tokens,
                    rec.output_tokens,
                    rec.thoughts_tokens,
                    rec.user_rating,
                    rec.corrected_sql,
                    rec.feedback_notes,
                    json.dumps(rec.audit_events),
                ),
            )
            conn.commit()
        return rec.query_id

    def record_feedback(
        self,
        query_id: str,
        rating: int,
        corrected_sql: str | None = None,
        notes: str | None = None,
    ) -> bool:
        """Attach user feedback (+1 / -1) and optional ground-truth SQL correction."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE query_telemetry
                SET user_rating = ?, corrected_sql = COALESCE(?, corrected_sql),
                    feedback_notes = COALESCE(?, feedback_notes)
                WHERE query_id = ?;
                """,
                (rating, corrected_sql, notes, query_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def list_recent(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM query_telemetry ORDER BY created_at DESC LIMIT ?;",
                (limit,),
            ).fetchall()
        return [
            {
                "query_id": r["query_id"],
                "created_at": r["created_at"],
                "question": r["question"],
                "dialect": r["dialect"],
                "backend_mode": r["backend_mode"],
                "retrieved_tables": json.loads(r["retrieved_tables_json"]),
                "generated_sql": r["generated_sql"],
                "sanitized_sql": r["sanitized_sql"],
                "guardrail_passed": bool(r["guardrail_passed"]),
                "guardrail_errors": json.loads(r["guardrail_errors_json"]),
                "execution_ms": r["execution_ms"],
                "total_latency_ms": r["total_latency_ms"],
                "row_count": r["row_count"],
                "prompt_tokens": r["prompt_tokens"],
                "output_tokens": r["output_tokens"],
                "thoughts_tokens": r["thoughts_tokens"],
                "user_rating": r["user_rating"],
                "corrected_sql": r["corrected_sql"],
                "feedback_notes": r["feedback_notes"],
            }
            for r in rows
        ]

    def summary_metrics(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    SUM(CASE WHEN guardrail_passed = 1 THEN 1 ELSE 0 END) AS guardrail_passed_count,
                    SUM(CASE WHEN guardrail_passed = 0 THEN 1 ELSE 0 END) AS guardrail_blocked_count,
                    ROUND(AVG(execution_ms), 2) AS avg_execution_ms,
                    ROUND(AVG(total_latency_ms), 2) AS avg_total_latency_ms,
                    SUM(prompt_tokens) AS total_prompt_tokens,
                    SUM(output_tokens) AS total_output_tokens,
                    SUM(CASE WHEN user_rating = 1 THEN 1 ELSE 0 END) AS positive_feedback,
                    SUM(CASE WHEN user_rating = -1 THEN 1 ELSE 0 END) AS negative_feedback,
                    SUM(CASE WHEN corrected_sql IS NOT NULL AND corrected_sql != '' THEN 1 ELSE 0 END) AS corrected_samples
                FROM query_telemetry;
                """
            ).fetchone()
        total = int(row["total_queries"] or 0)
        pos = int(row["positive_feedback"] or 0)
        neg = int(row["negative_feedback"] or 0)
        rated = pos + neg
        return {
            "total_queries": total,
            "guardrail_passed_count": int(row["guardrail_passed_count"] or 0),
            "guardrail_blocked_count": int(row["guardrail_blocked_count"] or 0),
            "avg_execution_ms": float(row["avg_execution_ms"] or 0.0),
            "avg_total_latency_ms": float(row["avg_total_latency_ms"] or 0.0),
            "total_prompt_tokens": int(row["total_prompt_tokens"] or 0),
            "total_output_tokens": int(row["total_output_tokens"] or 0),
            "positive_feedback": pos,
            "negative_feedback": neg,
            "approval_rate": round(pos / rated, 4) if rated else None,
            "corrected_samples": int(row["corrected_samples"] or 0),
        }

    def export_finetuning_jsonl(self) -> str:
        """Export approved or human-corrected queries as ChatML JSONL for LoRA/QLoRA retraining."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT question, dialect, retrieved_tables_json, sanitized_sql, corrected_sql, user_rating
                FROM query_telemetry
                WHERE (user_rating = 1 AND guardrail_passed = 1)
                   OR (corrected_sql IS NOT NULL AND corrected_sql != '')
                ORDER BY created_at ASC;
                """
            ).fetchall()

        lines: list[str] = []
        for r in rows:
            target_sql = (r["corrected_sql"] or r["sanitized_sql"]).strip()
            tables = ", ".join(json.loads(r["retrieved_tables_json"]))
            sample = {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"You are an enterprise Text-to-SQL specialist for {r['dialect'].upper()}. "
                            "Generate strictly read-only, schema-grounded SQL."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Relevant tables: {tables}\nQuestion: {r['question']}",
                    },
                    {
                        "role": "assistant",
                        "content": target_sql,
                    },
                ]
            }
            lines.append(json.dumps(sample))
        return "\n".join(lines)

    def render_prometheus_metrics(self) -> str:
        """Expose Prometheus text exposition format for AKS/GKE ServiceMonitor scraping."""
        m = self.summary_metrics()
        return "\n".join(
            [
                "# HELP text_to_sql_queries_total Total natural language SQL queries processed",
                "# TYPE text_to_sql_queries_total counter",
                f'text_to_sql_queries_total {m["total_queries"]}',
                "# HELP text_to_sql_guardrail_blocks_total Queries blocked by AST read-only guardrails",
                "# TYPE text_to_sql_guardrail_blocks_total counter",
                f'text_to_sql_guardrail_blocks_total {m["guardrail_blocked_count"]}',
                "# HELP text_to_sql_avg_execution_ms Average database query execution time in ms",
                "# TYPE text_to_sql_avg_execution_ms gauge",
                f'text_to_sql_avg_execution_ms {m["avg_execution_ms"]}',
                "# HELP text_to_sql_avg_latency_ms Average end-to-end agent latency in ms",
                "# TYPE text_to_sql_avg_latency_ms gauge",
                f'text_to_sql_avg_latency_ms {m["avg_total_latency_ms"]}',
                "# HELP text_to_sql_tokens_total Cumulative LLM tokens consumed",
                "# TYPE text_to_sql_tokens_total counter",
                f'text_to_sql_tokens_total{{type="prompt"}} {m["total_prompt_tokens"]}',
                f'text_to_sql_tokens_total{{type="output"}} {m["total_output_tokens"]}',
                "# HELP text_to_sql_feedback_total User feedback signals for continuous fine-tuning",
                "# TYPE text_to_sql_feedback_total counter",
                f'text_to_sql_feedback_total{{sentiment="positive"}} {m["positive_feedback"]}',
                f'text_to_sql_feedback_total{{sentiment="negative"}} {m["negative_feedback"]}',
                "",
            ]
        )
