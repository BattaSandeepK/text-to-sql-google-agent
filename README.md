# Production Text-to-SQL AI Agent (Google Antigravity SDK)

An end-to-end enterprise **Text-to-SQL AI Agent** built with the **Google Antigravity Python SDK** (`google-antigravity`), combining a **RAG metadata & few-shot retrieval pipeline**, **fine-tuned open-source LLMs (LoRA/QLoRA via vLLM) or Google Gemini / Vertex AI**, an **AST-powered SQL execution guardrail**, **continuous telemetry & fine-tuning feedback export**, and **Kubernetes (AKS + GKE) GPU autoscaling manifests**.

---

## Architecture Overview

```text
Natural Language Prompt
          │
          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  FastAPI REST Service & Web Console  (deploy/aks/api-deployment-and-hpa)│
│  POST /v1/query  •  POST /v1/validate  •  POST /v1/feedback  • /metrics │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│         Google Antigravity Multi-Agent Orchestrator (google-antigravity)│
│  • Root Agent: TextToSQLOrchestrator (Structured Output + BudgetConfig) │
│  • Subagents:  schema_retriever  &  sql_auditor                         │
│  • Safety:     Deny-by-default policies + @hooks.pre_tool_call_decide   │
│  • Backends:   Gemini API │ Vertex AI (Enterprise) │ vLLM LoRA (AKS GPU)│
└───────────┬──────────────────────────────────────────┬──────────────────┘
            │ 1. RAG Retrieval                         │ 2. AST Validation
            ▼                                          ▼
┌──────────────────────────────┐        ┌─────────────────────────────────┐
│ RAG Pipeline + Vector Store  │        │  SQL Execution Guardrail Layer  │
│ • Live DB Metadata Extractor │        │  • sqlglot Multi-Dialect AST    │
│ • 1-Hop FK Join Expansion    │        │  • Strictly Read-Only (SELECT)  │
│ • Historical SQL Few-Shots   │        │  • Anti-Hallucination Grounding │
│ • Gemini Embeddings / Qdrant │        │  • Automatic LIMIT Injection    │
└──────────────────────────────┘        └──────────────┬──────────────────┘
                                                       │ 3. Read-Only Exec
                                                       ▼
                                        ┌─────────────────────────────────┐
                                        │  Enterprise DB (SQLite/Postgres)│
                                        │  + Telemetry & QLoRA Export Loop│
                                        └─────────────────────────────────┘
```

---

## Project Structure

```text
text-to-sql-agent/
├── src/text_to_sql/
│   ├── config.py                    # Typed pydantic-settings config (Gemini / Vertex / vLLM / DB)
│   ├── cli.py                       # CLI: seed, index, ask, export-finetune, serve
│   ├── db/
│   │   ├── connector.py             # Read-only enforced SQLite & PostgreSQL executor
│   │   ├── metadata_extractor.py    # Catalog introspection, DDL slicing & FK join graph
│   │   └── seed_enterprise_db.py    # 9-table enterprise analytics warehouse + few-shot logs
│   ├── rag/
│   │   ├── embeddings.py            # Google GenAI (gemini-embedding-001/2) + Local Hybrid fallback
│   │   ├── vector_store.py          # Production Qdrant + Local NumPy cosine vector store
│   │   └── context_builder.py       # Token-budgeted RAG context builder with FK expansion
│   ├── guardrails/
│   │   └── sql_validator.py         # sqlglot AST read-only, anti-injection & schema grounding
│   ├── agents/
│   │   ├── schemas.py               # Pydantic structured-output schemas
│   │   ├── tools.py                 # Stateful Antigravity SDK custom tools (ToolContext)
│   │   ├── hooks.py                 # Pre-tool guardrail hook + deny-by-default policies
│   │   └── orchestrator.py          # Multi-agent factory (Gemini, Vertex AI, vLLM, Offline)
│   ├── telemetry/
│   │   └── store.py                 # SQLite telemetry ledger, Prometheus /metrics, ChatML export
│   └── api/
│       └── app.py                   # Production FastAPI REST API + Web Console
├── training/
│   ├── lora_config.yaml             # QLoRA 4-bit NF4 hyperparameters (Llama 3 / Mistral / Gemma)
│   └── finetune_qlora.py            # PEFT + TRL SFTTrainer pipeline for vLLM LoRA serving
├── deploy/
│   ├── aks/
│   │   ├── namespace-and-config.yaml
│   │   ├── qdrant-statefulset.yaml
│   │   ├── vllm-deployment.yaml     # AKS GPU node pool (nvidia.com/gpu) + vLLM HPA
│   │   ├── api-deployment-and-hpa.yaml # API Deployment, HPA (2-20), PDB, Ingress, ServiceMonitor
│   │   └── terraform/main.tf        # AKS Cluster + A100 GPU Pool + ACR IaC
│   └── gke/
│       └── vllm-gke-overlay.yaml    # Google Cloud GKE GPU + Vertex AI overlay
├── web/index.html                   # Interactive Enterprise Query & Telemetry Console
├── Dockerfile.api                   # Non-root production API container
├── Dockerfile.vllm                  # vLLM GPU inference server with --enable-lora
├── docker-compose.yml               # Local multi-container stack (API + Qdrant + optional GPU)
└── tests/                           # Unit & end-to-end pytest suite
```

---

## Quick Start

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure Your Google Agent Backend

Copy `.env.example` to `.env` and select your backend:

- **Google Gemini API (Default — Recommended):**
  Get a `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/app/api-keys) and set:
  ```env
  AGENT_BACKEND=gemini
  GEMINI_API_KEY=your-api-key
  EMBEDDING_BACKEND=gemini
  ```
- **Google Cloud Vertex AI / Gemini Enterprise Agent Platform:**
  ```env
  AGENT_BACKEND=vertex
  VERTEX_PROJECT_ID=your-gcp-project
  VERTEX_LOCATION=us-central1
  # Or Express Mode: VERTEX_EXPRESS_API_KEY=your-express-key
  ```
- **Fine-Tuned Open-Source LLM on AKS/GKE vLLM GPU Pool:**
  ```env
  AGENT_BACKEND=vllm
  VLLM_BASE_URL=http://vllm-sql-service:8000/v1
  VLLM_MODEL_NAME=sql-llama3-8b-lora
  ```
- **Zero-Credential Local Demo Mode:**
  ```env
  AGENT_BACKEND=offline
  ```

### 3. Run the API & Interactive Web Console

```bash
PYTHONPATH=src python -m text_to_sql.cli serve --port 8080
```

Open `http://localhost:8080` for the interactive Enterprise Query & Guardrail Console, or call the REST API directly:

```bash
curl -X POST http://localhost:8080/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the total completed revenue by region?"}'
```

### 4. Run Automated Tests

```bash
pytest -v
```

### 5. Continuous Fine-Tuning (QLoRA) & AKS Production Deployment

```bash
# Export human-approved & corrected SQL queries for LoRA retraining
curl http://localhost:8080/v1/telemetry/export-finetune > data/finetune_feedback.jsonl

# Validate dataset & launch QLoRA fine-tuning on GPU node
python training/finetune_qlora.py --config training/lora_config.yaml --dry-run
python training/finetune_qlora.py --config training/lora_config.yaml

# Provision AKS GPU cluster via Terraform & apply Kubernetes manifests
terraform -chdir=deploy/aks/terraform apply
kubectl apply -f deploy/aks/namespace-and-config.yaml
kubectl apply -f deploy/aks/qdrant-statefulset.yaml
kubectl apply -f deploy/aks/vllm-deployment.yaml
kubectl apply -f deploy/aks/api-deployment-and-hpa.yaml
```
