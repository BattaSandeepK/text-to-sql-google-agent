# Terraform IaC: 100% Google Cloud Stack for Production Text-to-SQL AI Agent
# Provisions: GKE Cluster + NVIDIA L4 GPU Pool, Artifact Registry, Cloud SQL PostgreSQL (pgvector),
# BigQuery Dataset, Cloud Firestore Native Database, and Workload Identity IAM bindings.

terraform {
  required_version = ">= 1.6.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

variable "project_id" {
  type = string
}

variable "region" {
  type    = string
  default = "us-central1"
}

variable "zone" {
  type    = string
  default = "us-central1-a"
}

provider "google" {
  project = var.project_id
  region  = var.region
}

# 1. Artifact Registry for API & vLLM Gemma 4 images
resource "google_artifact_registry_repository" "repo" {
  location      = var.region
  repository_id = "text-to-sql"
  format        = "DOCKER"
  description   = "Containers for Google Antigravity Text-to-SQL Agent and Gemma 4 vLLM"
}

# 2. Dedicated Workload Identity Service Account (Least Privilege)
resource "google_service_account" "agent_sa" {
  account_id   = "text-to-sql-agent"
  display_name = "Production Text-to-SQL Google Antigravity Agent"
}

locals {
  agent_roles = [
    "roles/aiplatform.user",      # Vertex AI / Gemini Enterprise Agent Platform
    "roles/bigquery.dataViewer",  # Strictly read-only BigQuery data access
    "roles/bigquery.jobUser",     # Execute read-only BigQuery query jobs
    "roles/cloudsql.client",      # Cloud SQL PostgreSQL pgvector access
    "roles/datastore.user",       # Cloud Firestore telemetry & feedback store
  ]
}

resource "google_project_iam_member" "agent_iam" {
  for_each = toset(local.agent_roles)
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.agent_sa.email}"
}

# 3. Google BigQuery Enterprise Analytics Dataset
resource "google_bigquery_dataset" "analytics" {
  dataset_id  = "enterprise_analytics"
  location    = "US"
  description = "Target enterprise analytics dataset queried read-only by Text-to-SQL Agent"
}

# 4. Cloud SQL for PostgreSQL 16 (pgvector RAG store)
resource "google_sql_database_instance" "pgvector" {
  name             = "text-to-sql-pgvector"
  database_version = "POSTGRES_16"
  region           = var.region

  settings {
    tier = "db-custom-2-7680"
    database_flags {
      name  = "cloudsql.enable_pgvector"
      value = "on"
    }
    backup_configuration {
      enabled = true
    }
  }
  deletion_protection = true
}

resource "google_sql_database" "rag_db" {
  name     = "rag_vectors"
  instance = google_sql_database_instance.pgvector.name
}

# 5. Cloud Firestore Enterprise Database (Telemetry & Continuous Feedback)
resource "google_firestore_database" "telemetry" {
  project     = var.project_id
  name        = "(default)"
  location_id = "nam5"
  type        = "FIRESTORE_NATIVE"
}

# 6. GKE Cluster + Autoscaling NVIDIA L4 GPU Node Pool for QLoRA Gemma 4 vLLM
resource "google_container_cluster" "gke" {
  name                     = "text-to-sql-gke"
  location                 = var.zone
  remove_default_node_pool = true
  initial_node_count       = 1

  workload_identity_config {
    workload_pool = "${var.project_id}.svc.id.goog"
  }
}

resource "google_container_node_pool" "cpu_pool" {
  name       = "api-cpu-pool"
  location   = var.zone
  cluster    = google_container_cluster.gke.name
  node_count = 2

  autoscaling {
    min_node_count = 2
    max_node_count = 6
  }

  node_config {
    machine_type    = "e2-standard-4"
    service_account = google_service_account.agent_sa.email
    oauth_scopes    = ["https://www.googleapis.com/auth/cloud-platform"]
  }
}

resource "google_container_node_pool" "gpu_pool" {
  name       = "gemma4-gpu-pool"
  location   = var.zone
  cluster    = google_container_cluster.gke.name
  node_count = 1

  autoscaling {
    min_node_count = 0
    max_node_count = 4
  }

  node_config {
    machine_type    = "g2-standard-8"
    service_account = google_service_account.agent_sa.email
    oauth_scopes    = ["https://www.googleapis.com/auth/cloud-platform"]
    guest_accelerator {
      type  = "nvidia-l4"
      count = 1
      gpu_driver_installation_config {
        gpu_driver_version = "DEFAULT"
      }
    }
    taint {
      key    = "nvidia.com/gpu"
      value  = "present"
      effect = "NO_SCHEDULE"
    }
  }
}

output "gke_cluster_name" {
  value = google_container_cluster.gke.name
}

output "artifact_registry_url" {
  value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.repo.repository_id}"
}

output "cloud_sql_connection_name" {
  value = google_sql_database_instance.pgvector.connection_name
}
