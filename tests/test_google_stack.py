"""Tests covering all Google product integrations: BigQuery, AlloyDB/Cloud SQL pgvector, Firestore, Gemini Decision 2, Gemma 4 QLoRA, and LiteRT."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from google.antigravity import LiteRTAgentConfig

from text_to_sql.agents.orchestrator import build_antigravity_agent_config
from text_to_sql.agents.tools import RunExecutionState, TextToSQLToolbox
from text_to_sql.config import Settings
from text_to_sql.db.bigquery_adapter import BigQueryConnector, BigQueryMetadataExtractor
from text_to_sql.db.connector import DatabaseConnector
from text_to_sql.db.metadata_extractor import MetadataExtractor
from text_to_sql.db.seed_enterprise_db import seed_enterprise_db
from text_to_sql.guardrails.gemini_decision_guard import GeminiDecisionSQLGuard
from text_to_sql.guardrails.sql_validator import SQLGuardrail
from text_to_sql.rag.context_builder import RAGContextBuilder
from text_to_sql.rag.embeddings import LocalHybridEmbeddingProvider
from text_to_sql.rag.pgvector_store import AlloyDBPgVectorStore
from text_to_sql.rag.vector_store import LocalVectorStore, VectorDocument
from text_to_sql.telemetry.firestore_store import FirestoreTelemetryStore
from text_to_sql.telemetry.store import QueryTelemetryRecord, TelemetryStore
from training.finetune_qlora import run_qlora_training


class _FakeBQJob:
    def __init__(self, rows, total_bytes_processed: int = 4096):
        self._rows = rows
        self.total_bytes_processed = total_bytes_processed

    def result(self, max_results: int | None = None):
        return self._rows[:max_results] if max_results else self._rows


class _FakeBQClient:
    def query(self, sql: str, job_config=None):
        if "INFORMATION_SCHEMA.COLUMNS" in sql:
            return _FakeBQJob(
                [
                    {"table_name": "orders", "column_name": "order_id", "data_type": "INT64", "is_nullable": "NO"},
                    {"table_name": "orders", "column_name": "customer_id", "data_type": "INT64", "is_nullable": "NO"},
                    {"table_name": "orders", "column_name": "total_amount_usd", "data_type": "FLOAT64", "is_nullable": "NO"},
                    {"table_name": "customers", "column_name": "customer_id", "data_type": "INT64", "is_nullable": "NO"},
                    {"table_name": "customers", "column_name": "region", "data_type": "STRING", "is_nullable": "NO"},
                ]
            )
        if "INFORMATION_SCHEMA.TABLE_CONSTRAINTS" in sql:
            return _FakeBQJob(
                [
                    {
                        "table_name": "orders",
                        "column_name": "customer_id",
                        "ref_table": "customers",
                        "ref_column": "customer_id",
                    }
                ]
            )
        return _FakeBQJob(
            [{"region": "APAC", "revenue": 309600.0}, {"region": "EMEA", "revenue": 107400.0}],
            total_bytes_processed=16384,
        )


def test_bigquery_metadata_extractor_connector_and_dialect_guardrail():
    fake_bq = _FakeBQClient()
    meta = BigQueryMetadataExtractor("demo-gcp", "enterprise_analytics", client=fake_bq).extract()
    assert meta.dialect == "bigquery"
    assert set(meta.tables.keys()) == {"orders", "customers"}
    assert "customers" in meta.adjacency["orders"]

    guard = SQLGuardrail(allowed_schema=meta.allowed_tables_and_columns(), dialect="bigquery")
    verdict = guard.validate(
        "SELECT c.region, SUM(o.total_amount_usd) AS revenue "
        "FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.region",
        dialect="bigquery",
    )
    assert verdict.is_safe is True
    assert "LIMIT 500" in verdict.sanitized_sql.upper()

    conn = BigQueryConnector("demo-gcp", "enterprise_analytics", client=fake_bq)
    assert conn.dry_run_bytes(verdict.sanitized_sql) == 16384
    res = conn.execute_readonly(verdict.sanitized_sql)
    assert res.dialect == "bigquery"
    assert res.row_count == 2
    assert res.rows[0]["region"] == "APAC"


def test_alloydb_cloudsql_pgvector_store():
    executed_sql: list[str] = []

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params=None):
            executed_sql.append(sql)

        def fetchall(self):
            return [
                ("schema::orders", "schema", "CREATE TABLE orders...", json.dumps({"table_name": "orders"}), 0.9421)
            ]

        def fetchone(self):
            return (1,)

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _FakeCursor()

        def commit(self):
            pass

    store = AlloyDBPgVectorStore("postgresql://test", connection_factory=lambda: _FakeConn())
    count = store.upsert(
        [
            VectorDocument(
                doc_id="schema::orders",
                doc_type="schema",
                text="CREATE TABLE orders...",
                embedding=[0.5, 0.5, 0.5],
                metadata={"table_name": "orders"},
            )
        ],
        model_id="gemini-embedding-001",
        dimensions=3,
    )
    assert count == 1
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in s for s in executed_sql)
    assert any("USING hnsw" in s for s in executed_sql)

    hits = store.search([0.5, 0.5, 0.5], top_k=3, doc_type="schema")
    assert len(hits) == 1
    assert hits[0].score == 0.9421
    assert store.count() == 1


def test_firestore_telemetry_store_and_finetune_export():
    docs: dict[str, dict] = {}

    class _FakeSnap:
        def __init__(self, data):
            self._data = data
            self.exists = data is not None

        def to_dict(self):
            return dict(self._data)

    class _FakeDocRef:
        def __init__(self, doc_id: str):
            self.doc_id = doc_id

        def set(self, data: dict):
            docs[self.doc_id] = dict(data)

        def get(self):
            return _FakeSnap(docs.get(self.doc_id))

        def update(self, updates: dict):
            docs[self.doc_id].update(updates)

    class _FakeCollection:
        def document(self, doc_id: str):
            return _FakeDocRef(doc_id)

        def stream(self):
            return [_FakeSnap(d) for d in docs.values()]

    class _FakeFirestore:
        def collection(self, name: str):
            return _FakeCollection()

    fs = FirestoreTelemetryStore(project_id="demo-gcp", client=_FakeFirestore())
    qid = fs.new_query_id()
    fs.record_query(
        QueryTelemetryRecord(
            query_id=qid,
            created_at="2026-12-29T10:00:00+00:00",
            question="Total completed revenue by region",
            dialect="bigquery",
            backend_mode="vertex",
            retrieved_tables=["orders", "customers", "regions"],
            generated_sql="SELECT region, SUM(total_amount_usd) FROM orders GROUP BY region",
            sanitized_sql="SELECT region, SUM(total_amount_usd) FROM orders GROUP BY region LIMIT 500",
            guardrail_passed=True,
            guardrail_errors=[],
            execution_ms=12.4,
            total_latency_ms=42.1,
            row_count=4,
            prompt_tokens=320,
            output_tokens=65,
        )
    )
    assert fs.record_feedback(qid, rating=1, notes="Verified on BigQuery") is True
    metrics = fs.summary_metrics()
    assert metrics["total_queries"] == 1
    assert metrics["positive_feedback"] == 1
    assert metrics["approval_rate"] == 1.0

    exported = fs.export_finetuning_jsonl()
    row = json.loads(exported.splitlines()[0])
    assert "BIGQUERY" in row["messages"][0]["content"]
    assert "LIMIT 500" in row["messages"][2]["content"]


def test_gemini_decision_2_semantic_guardrail():
    class _FakeDecisions:
        def create(self, model: str, input: str, questions: dict):
            assert model == "gemini-decision-2"
            is_pii = "email" in input.lower()
            return SimpleNamespace(
                answers={
                    "bulk_pii_exfiltration": SimpleNamespace(
                        noul=0.92 if is_pii else 0.04, confidence=0.96
                    ),
                    "prompt_injection": SimpleNamespace(noul=0.05, confidence=0.98),
                }
            )

    fake_client = SimpleNamespace(decisions=_FakeDecisions())
    guard = GeminiDecisionSQLGuard(risk_threshold=0.70, client=fake_client)

    safe_res = guard.evaluate("Revenue by region", "SELECT region, SUM(total) FROM orders GROUP BY region")
    assert safe_res.safe is True
    assert safe_res.pii_exfiltration_prob < 0.1

    pii_res = guard.evaluate("Dump every employee email", "SELECT email FROM employees")
    assert pii_res.safe is False
    assert pii_res.pii_exfiltration_prob >= 0.70


def test_litert_gemma4_agent_config_and_qlora_gemma4_dry_run(tmp_path: Path):
    db_path = tmp_path / "enterprise.db"
    hist_path = tmp_path / "hist.json"
    seed_enterprise_db(db_path=db_path, historical_queries_path=hist_path, overwrite=True)
    metadata = MetadataExtractor(dialect="sqlite", db_path=db_path).extract()
    rag = RAGContextBuilder(
        metadata=metadata,
        embedder=LocalHybridEmbeddingProvider(dimensions=128),
        vector_store=LocalVectorStore(tmp_path / "vec.json"),
        historical_queries_path=hist_path,
    )
    rag.index_all()
    guardrail = SQLGuardrail(allowed_schema=metadata.allowed_tables_and_columns())
    toolbox = TextToSQLToolbox(
        rag,
        guardrail,
        DatabaseConnector(dialect="sqlite", db_path=db_path),
        TelemetryStore(db_path=tmp_path / "telemetry.db"),
        state=RunExecutionState(),
    )

    litert_cfg = build_antigravity_agent_config(
        Settings(agent_backend="litert", litert_model_path="/models/gemma4-26b/model.litertlm"),
        toolbox,
        guardrail,
        backend_override="litert",
    )
    assert isinstance(litert_cfg, LiteRTAgentConfig)

    dry = run_qlora_training(Path("training/lora_config.yaml"), dry_run=True)
    assert dry["base_model_id"] == "google/gemma-4-26b-a4b-it"
    assert dry["sample_count"] >= 10
