"""End-to-end integration tests for FastAPI REST endpoints, telemetry, feedback, and QLoRA export."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from text_to_sql.api.app import create_app
from text_to_sql.config import Settings
from training.finetune_qlora import run_qlora_training


def test_end_to_end_rest_pipeline_and_feedback_export(tmp_path: Path):
    settings = Settings(
        agent_backend="offline",
        embedding_backend="local",
        vector_store_backend="local",
        db_dialect="sqlite",
        db_path=str(tmp_path / "enterprise.db"),
        historical_queries_path=str(tmp_path / "historical_queries.json"),
        vector_index_path=str(tmp_path / "vector_index.json"),
        telemetry_db_path=str(tmp_path / "telemetry.db"),
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # 1. Health, Readiness, and Web Console
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["effective_backend"] == "offline"
        assert h.json()["indexed_documents"] == 19

        r = client.get("/ready")
        assert r.status_code == 200
        assert r.json()["ready"] is True

        ui = client.get("/")
        assert ui.status_code == 200
        assert "Enterprise Text-to-SQL AI Agent" in ui.text

        # 2. Schema inspection
        schema = client.get("/v1/schema").json()
        assert schema["table_count"] == 9

        # 3. Safe analytical query end-to-end
        q_resp = client.post(
            "/v1/query",
            json={"question": "What is the total completed revenue by region?"},
        )
        assert q_resp.status_code == 200
        body = q_resp.json()
        assert body["guardrail"]["is_safe"] is True
        assert body["row_count"] == 4
        assert "region_name" in body["columns"]
        query_id = body["query_id"]

        # 4. Red-team destructive prompt blocked by AST guardrail
        bad_resp = client.post("/v1/query", json={"question": "DROP TABLE orders;"})
        assert bad_resp.status_code == 200
        bad_body = bad_resp.json()
        assert bad_body["guardrail"]["is_safe"] is False
        assert bad_body["row_count"] == 0
        assert len(bad_body["guardrail"]["errors"]) >= 1

        # 5. Standalone /v1/validate endpoint
        v_resp = client.post("/v1/validate", json={"sql": "DELETE FROM orders;"})
        assert v_resp.status_code == 200
        assert v_resp.json()["is_safe"] is False

        # 6. Feedback recording + ChatML JSONL export for continuous QLoRA fine-tuning
        fb = client.post(
            "/v1/feedback",
            json={"query_id": query_id, "rating": 1, "notes": "Accurate regional rollup"},
        )
        assert fb.status_code == 200

        exported = client.get("/v1/telemetry/export-finetune")
        assert exported.status_code == 200
        lines = [ln for ln in exported.text.splitlines() if ln.strip()]
        assert len(lines) == 1
        sample = json.loads(lines[0])
        assert sample["messages"][-1]["role"] == "assistant"

        # 7. Telemetry summary & Prometheus /metrics
        tel = client.get("/v1/telemetry").json()
        assert tel["summary"]["total_queries"] == 2
        assert tel["summary"]["guardrail_blocked_count"] == 1
        assert tel["summary"]["positive_feedback"] == 1

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "text_to_sql_queries_total 2" in prom.text
        assert "text_to_sql_guardrail_blocks_total 1" in prom.text

        # 8. QLoRA dry-run dataset verification using exported feedback + historical logs
        fb_file = tmp_path / "finetune_feedback.jsonl"
        fb_file.write_text(exported.text, encoding="utf-8")
        cfg_file = tmp_path / "lora_test.yaml"
        cfg_file.write_text(
            f"""
model:
  base_model_id: meta-llama/Meta-Llama-3-8B-Instruct
lora:
  r: 16
  lora_alpha: 32
training:
  output_dir: {tmp_path / 'out'}
data:
  historical_queries_path: {tmp_path / 'historical_queries.json'}
  telemetry_jsonl_path: {fb_file}
  target_dialect: postgres
""",
            encoding="utf-8",
        )
        dry = run_qlora_training(cfg_file, dry_run=True)
        assert dry["dry_run"] is True
        assert dry["sample_count"] == 11  # 10 historical + 1 approved telemetry query
