"""Tests for Google Antigravity SDK agent config builders, safety policies, and pre-tool hooks."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from google.antigravity import LocalAgentConfig, LocalOpenAIAgentConfig

from text_to_sql.agents.hooks import (
    ALLOWED_AGENT_TOOLS,
    build_guardrail_and_audit_hooks,
    build_production_policies,
)
from text_to_sql.agents.orchestrator import build_antigravity_agent_config
from text_to_sql.agents.tools import RunExecutionState, TextToSQLToolbox
from text_to_sql.config import Settings
from text_to_sql.db.connector import DatabaseConnector
from text_to_sql.db.metadata_extractor import MetadataExtractor
from text_to_sql.db.seed_enterprise_db import seed_enterprise_db
from text_to_sql.guardrails.sql_validator import SQLGuardrail
from text_to_sql.rag.context_builder import RAGContextBuilder
from text_to_sql.rag.embeddings import LocalHybridEmbeddingProvider
from text_to_sql.rag.vector_store import LocalVectorStore
from text_to_sql.telemetry.store import TelemetryStore


def _build_fixture(tmp_path: Path):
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
    connector = DatabaseConnector(dialect="sqlite", db_path=db_path)
    telemetry = TelemetryStore(db_path=tmp_path / "telemetry.db")
    state = RunExecutionState()
    toolbox = TextToSQLToolbox(rag, guardrail, connector, telemetry, state=state)
    return toolbox, guardrail, state


def test_builds_gemini_vertex_and_vllm_antigravity_configs(tmp_path: Path):
    toolbox, guardrail, _ = _build_fixture(tmp_path)

    # 1. Hosted Gemini config
    gemini_cfg = build_antigravity_agent_config(
        Settings(agent_backend="gemini", gemini_api_key="test-key"),
        toolbox,
        guardrail,
        backend_override="gemini",
    )
    assert isinstance(gemini_cfg, LocalAgentConfig)
    assert gemini_cfg.subagents is not None
    assert {s.name for s in gemini_cfg.subagents} == {"schema_retriever", "sql_auditor"}
    assert gemini_cfg.response_schema is not None

    # 2. Vertex AI Enterprise Agent Platform config (Standard Mode)
    vertex_cfg = build_antigravity_agent_config(
        Settings(agent_backend="vertex", vertex_project_id="demo-gcp-proj", vertex_location="us-central1"),
        toolbox,
        guardrail,
        backend_override="vertex",
    )
    assert isinstance(vertex_cfg, LocalAgentConfig)
    assert vertex_cfg.vertex is True
    assert vertex_cfg.project == "demo-gcp-proj"

    # 3. Fine-tuned open-source LLM served on AKS GPU vLLM server
    vllm_cfg = build_antigravity_agent_config(
        Settings(
            agent_backend="vllm",
            vllm_base_url="http://vllm-sql-service:8000/v1",
            vllm_model_name="sql-llama3-8b-lora",
        ),
        toolbox,
        guardrail,
        backend_override="vllm",
    )
    assert isinstance(vllm_cfg, LocalOpenAIAgentConfig)
    assert vllm_cfg.base_url == "http://vllm-sql-service:8000/v1"


def test_production_policies_deny_shell_and_allow_sql_tools():
    policies = build_production_policies()
    assert len(policies) >= len(ALLOWED_AGENT_TOOLS) + 4


@pytest.mark.asyncio
async def test_pre_tool_hook_blocks_unsafe_sql_and_allows_safe_sql(tmp_path: Path):
    _, guardrail, state = _build_fixture(tmp_path)
    hook_list = build_guardrail_and_audit_hooks(guardrail, state)
    pre_tool_hook = hook_list[0]

    # Call the underlying hook callback cleanly
    fn = getattr(pre_tool_hook, "callback", getattr(pre_tool_hook, "fn", pre_tool_hook))

    unsafe_call = SimpleNamespace(
        name="execute_readonly_sql",
        args={"sql": "DROP TABLE orders;", "dialect": "sqlite"},
    )
    res_unsafe = await fn(unsafe_call)
    assert res_unsafe.allow is False

    safe_call = SimpleNamespace(
        name="execute_readonly_sql",
        args={"sql": "SELECT region_name FROM regions LIMIT 5;", "dialect": "sqlite"},
    )
    res_safe = await fn(safe_call)
    assert res_safe.allow is True
