# Production Text-to-SQL AI Agent — Powered by Google Agents, Databases & Models

An end-to-end enterprise **Text-to-SQL AI Agent** built natively on the **Google AI & Google Cloud stack**:

| Layer | Google Product Used | Purpose |
| :--- | :--- | :--- |
| **Agent Orchestration** | **Google Antigravity SDK (`google-antigravity`)** | Multi-agent root orchestrator + `schema_retriever` & `sql_auditor` subagents, `ToolContext`, deny-by-default policies, `@hooks.pre_tool_call_decide` SQL gating |
| **Frontier & Open Models** | **Vertex AI / Gemini**, **Google Gemma 4 (`gemma-4-26b-a4b-it` / `gemma-4-31b-it`)**, **Google LiteRT** | Hosted Gemini reasoning, QLoRA fine-tuned Gemma 4 on vLLM GPU pools, or on-device LiteRT Gemma 4 |
| **Embeddings** | **Gemini Embeddings (`gemini-embedding-001` / `gemini-embedding-2`)** | High-precision semantic indexing of database schemas, FKs, and historical SQL query logs |
| **Target Analytics DB** | **Google BigQuery** & **Cloud SQL / AlloyDB for PostgreSQL** | Live `INFORMATION_SCHEMA` extraction, dry-run byte-scan caps (`maximum_bytes_billed`), read-only GoogleSQL / PostgreSQL execution |
| **Vector Database** | **Cloud SQL / AlloyDB for PostgreSQL (`pgvector` HNSW)** | Managed Google Cloud cosine-similarity vector store for schema slices & few-shot SQL examples |
| **Telemetry & Feedback DB** | **Cloud Firestore Enterprise** | Query traces, guardrail audits, token usage, user ratings, and ChatML JSONL export for continuous QLoRA retraining |
| **Security Guardrails** | **`sqlglot` Multi-Dialect AST** + **Google Gemini Decision 2 (`gemini-decision-2`)** | Strictly read-only AST enforcement, schema-hallucination blocking, automatic `LIMIT` caps, and optional calibrated PII/injection scoring |
| **Production Deployment** | **GKE (NVIDIA L4/A100 GPU + HPA)** & **Google Cloud Run** (+ AKS multi-cloud option) | Containerized REST API, Workload Identity, Cloud SQL Auth Proxy, Managed Prometheus, and Terraform IaC |

---

## Architecture Overview

```text
Natural Language Prompt
          │
          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  FastAPI REST Service & Web Console  (GKE / Cloud Run / AKS)            │
│  POST /v1/query  •  POST /v1/validate  •  POST /v1/feedback  • /metrics │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│       Google Antigravity Multi-Agent Orchestrator (google-antigravity)  │
│  • Root Agent: TextToSQLOrchestrator (Structured Output + BudgetConfig) │
│  • Subagents:  schema_retriever  &  sql_auditor                         │
│  • Safety:     Deny-by-default policies + @hooks.pre_tool_call_decide   │
│  • Models:     Vertex AI Gemini │ Gemma 4 QLoRA (vLLM GPU) │ LiteRT     │
└───────────┬──────────────────────────────────────────┬──────────────────┘
            │ 1. RAG Retrieval                         │ 2. Dual Guardrail
            ▼                                          ▼
┌──────────────────────────────┐        ┌─────────────────────────────────┐
│ Gemini Embeddings + pgvector │        │  Layer 1: sqlglot AST Guardrail │
│ • BigQuery / Cloud SQL Schema│        │  Layer 2: Gemini Decision 2     │
│ • 1-Hop FK Join Expansion    │        │  • Read-Only SELECT / CTE Only  │
│ • Historical SQL Few-Shots   │        │  • Anti-Hallucination Grounding │
└──────────────────────────────┘        └──────────────┬──────────────────┘
                                                       │ 3. Read-Only Exec
                                                       ▼
                                        ┌─────────────────────────────────┐
                                        │  BigQuery / Cloud SQL Postgres  │
                                        │  + Cloud Firestore Telemetry &  │
                                        │    Continuous Gemma 4 QLoRA Loop│
                                        └─────────────────────────────────┘
```

---

## Quick Start

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[gcp,dev]"
```

### 2. Configure Your Google Stack

Copy `.env.example` to `.env`:

- **Google Cloud Vertex AI + BigQuery + Cloud SQL `pgvector` + Cloud Firestore (Production Google Stack):**
  ```env
  AGENT_BACKEND=vertex
  VERTEX_PROJECT_ID=your-gcp-project
  VERTEX_LOCATION=us-central1
  EMBEDDING_BACKEND=gemini
  GEMINI_EMBEDDING_MODEL=gemini-embedding-001
  DB_DIALECT=bigquery
  BIGQUERY_PROJECT_ID=your-gcp-project
  BIGQUERY_DATASET=enterprise_analytics
  VECTOR_STORE_BACKEND=pgvector
  PGVECTOR_DATABASE_URL=postgresql://rag_user:pass@127.0.0.1:5432/rag_vectors
  TELEMETRY_BACKEND=firestore
  FIRESTORE_PROJECT_ID=your-gcp-project
  ```
- **Google Gemini Developer API:** Get an API key from [Google AI Studio](https://aistudio.google.com/app/api-keys) and set `AGENT_BACKEND=gemini` + `GEMINI_API_KEY=...`.
- **Fine-Tuned Google Gemma 4 on GKE/AKS GPU vLLM:** Set `AGENT_BACKEND=vllm`, `VLLM_BASE_URL=http://vllm-gemma4-service:8000/v1`, `VLLM_MODEL_NAME=sql-gemma4-26b-lora`.
- **Google LiteRT On-Device Gemma 4:** Set `AGENT_BACKEND=litert` + `LITERT_MODEL_PATH=~/.litert-lm/models/gemma4-26b/model.litertlm`.
- **Zero-Credential Local Demo Mode:** Set `AGENT_BACKEND=offline` (uses bundled 9-table enterprise SQLite warehouse).

### 3. Run Locally & Test

```bash
pytest -v
PYTHONPATH=src python -m text_to_sql.cli ask "What is the total completed revenue by region?"
PYTHONPATH=src python -m text_to_sql.cli serve --port 8080
```

### 4. Fine-Tune Google Gemma 4 (QLoRA) & Deploy on Google Cloud

```bash
# Export Cloud Firestore / SQLite approved & corrected queries for Gemma 4 QLoRA retraining
curl http://localhost:8080/v1/telemetry/export-finetune > data/finetune_feedback.jsonl
python training/finetune_qlora.py --config training/lora_config.yaml --dry-run

# Provision full Google Cloud infrastructure (GKE GPU, Cloud SQL pgvector, BigQuery, Firestore, IAM)
terraform -chdir=deploy/gcp/terraform apply

# Deploy Google Antigravity Orchestrator + Gemma 4 vLLM GPU server to GKE
kubectl apply -f deploy/gcp/gke/namespace-and-config.yaml
kubectl apply -f deploy/gcp/gke/vllm-gemma4-deployment.yaml
kubectl apply -f deploy/gcp/gke/api-deployment-and-hpa.yaml

# Or deploy serverlessly on Google Cloud Run
gcloud run services replace deploy/gcp/cloud-run/service.yaml --region=us-central1
```

Multi-cloud AKS GPU manifests remain available in [`deploy/aks/`](deploy/aks/) for hybrid Azure/Google clients.
