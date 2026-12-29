"""Google Cloud Firestore Enterprise telemetry ledger and continuous fine-tuning store."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from text_to_sql.telemetry.store import QueryTelemetryRecord


class FirestoreTelemetryStore:
    """Stores Text-to-SQL query traces, guardrail audits, and feedback in Cloud Firestore."""

    def __init__(
        self,
        project_id: str | None = None,
        database: str = "(default)",
        collection_name: str = "text_to_sql_telemetry",
        client: Any | None = None,
    ) -> None:
        self.project_id = project_id
        self.database = database
        self.collection_name = collection_name
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google.cloud import firestore  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Install Cloud Firestore support with: pip install 'text-to-sql-google-agent[gcp]'"
            ) from exc
        self._client = firestore.Client(project=self.project_id, database=self.database)
        return self._client

    def new_query_id(self) -> str:
        return f"qry_{uuid.uuid4().hex[:12]}"

    def record_query(self, rec: QueryTelemetryRecord) -> str:
        doc_ref = self._get_client().collection(self.collection_name).document(rec.query_id)
        doc_ref.set(
            {
                "query_id": rec.query_id,
                "created_at": rec.created_at or datetime.now(timezone.utc).isoformat(),
                "question": rec.question,
                "dialect": rec.dialect,
                "backend_mode": rec.backend_mode,
                "retrieved_tables": list(rec.retrieved_tables),
                "generated_sql": rec.generated_sql,
                "sanitized_sql": rec.sanitized_sql,
                "guardrail_passed": bool(rec.guardrail_passed),
                "guardrail_errors": list(rec.guardrail_errors),
                "execution_ms": float(rec.execution_ms),
                "total_latency_ms": float(rec.total_latency_ms),
                "row_count": int(rec.row_count),
                "prompt_tokens": int(rec.prompt_tokens),
                "output_tokens": int(rec.output_tokens),
                "thoughts_tokens": int(rec.thoughts_tokens),
                "user_rating": rec.user_rating,
                "corrected_sql": rec.corrected_sql,
                "feedback_notes": rec.feedback_notes,
                "audit_events": list(rec.audit_events),
            }
        )
        return rec.query_id

    def record_feedback(
        self,
        query_id: str,
        rating: int,
        corrected_sql: str | None = None,
        notes: str | None = None,
    ) -> bool:
        doc_ref = self._get_client().collection(self.collection_name).document(query_id)
        snap = doc_ref.get()
        if not getattr(snap, "exists", False):
            return False
        updates: dict[str, Any] = {"user_rating": rating}
        if corrected_sql is not None:
            updates["corrected_sql"] = corrected_sql
        if notes is not None:
            updates["feedback_notes"] = notes
        doc_ref.update(updates)
        return True

    def _all_docs(self) -> list[dict[str, Any]]:
        col = self._get_client().collection(self.collection_name)
        docs = [snap.to_dict() for snap in col.stream()]
        docs.sort(key=lambda d: str(d.get("created_at", "")), reverse=True)
        return docs

    def list_recent(self, limit: int = 25) -> list[dict[str, Any]]:
        return self._all_docs()[:limit]

    def summary_metrics(self) -> dict[str, Any]:
        docs = self._all_docs()
        total = len(docs)
        passed = sum(1 for d in docs if d.get("guardrail_passed"))
        blocked = total - passed
        avg_exec = round(sum(float(d.get("execution_ms", 0.0)) for d in docs) / total, 2) if total else 0.0
        avg_lat = round(sum(float(d.get("total_latency_ms", 0.0)) for d in docs) / total, 2) if total else 0.0
        pos = sum(1 for d in docs if d.get("user_rating") == 1)
        neg = sum(1 for d in docs if d.get("user_rating") == -1)
        rated = pos + neg
        return {
            "total_queries": total,
            "guardrail_passed_count": passed,
            "guardrail_blocked_count": blocked,
            "avg_execution_ms": avg_exec,
            "avg_total_latency_ms": avg_lat,
            "total_prompt_tokens": sum(int(d.get("prompt_tokens", 0)) for d in docs),
            "total_output_tokens": sum(int(d.get("output_tokens", 0)) for d in docs),
            "positive_feedback": pos,
            "negative_feedback": neg,
            "approval_rate": round(pos / rated, 4) if rated else None,
            "corrected_samples": sum(1 for d in docs if d.get("corrected_sql")),
        }

    def export_finetuning_jsonl(self) -> str:
        docs = self._all_docs()
        lines: list[str] = []
        for d in reversed(docs):
            approved = d.get("user_rating") == 1 and d.get("guardrail_passed")
            corrected = bool(d.get("corrected_sql"))
            if not (approved or corrected):
                continue
            target_sql = str(d.get("corrected_sql") or d.get("sanitized_sql") or "").strip()
            tables = ", ".join(d.get("retrieved_tables", []))
            lines.append(
                json.dumps(
                    {
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    f"You are an enterprise Text-to-SQL specialist for {str(d.get('dialect', 'bigquery')).upper()}. "
                                    "Generate strictly read-only, schema-grounded SQL."
                                ),
                            },
                            {
                                "role": "user",
                                "content": f"Relevant tables: {tables}\nQuestion: {d.get('question', '')}",
                            },
                            {"role": "assistant", "content": target_sql},
                        ]
                    }
                )
            )
        return "\n".join(lines)

    def render_prometheus_metrics(self) -> str:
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
                "",
            ]
        )
