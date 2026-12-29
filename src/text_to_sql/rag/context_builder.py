"""Precision RAG context-window builder with FK join-graph expansion and token budgeting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from text_to_sql.db.metadata_extractor import DatabaseMetadata
from text_to_sql.rag.embeddings import EmbeddingProvider
from text_to_sql.rag.vector_store import VectorDocument, VectorStore


@dataclass
class PrecisionContext:
    """Grounded, token-budgeted schema slices and few-shot examples for SQL synthesis."""

    question: str
    dialect: str
    retrieved_tables: list[str]
    fk_expanded_tables: list[str]
    schema_ddl: str
    few_shot_examples: list[dict[str, Any]]
    estimated_tokens: int
    scores: dict[str, float] = field(default_factory=dict)

    def render_prompt_block(self) -> str:
        """Format the retrieved context into a deterministic LLM prompt payload."""
        sections = [
            f"### Target SQL Dialect: {self.dialect.upper()}",
            "### Grounded Schema Slices (use ONLY these tables and columns):",
            "```sql",
            self.schema_ddl,
            "```",
        ]
        if self.few_shot_examples:
            sections.append("### Verified Historical SQL Examples (Few-Shot):")
            for idx, ex in enumerate(self.few_shot_examples, start=1):
                rule = ex.get("business_rule", "")
                rule_line = f"\nBusiness Rule: {rule}" if rule else ""
                sections.append(
                    f"Example {idx} (similarity={ex.get('score', 0.0)}):\n"
                    f"Question: {ex['question']}{rule_line}\n"
                    f"SQL:\n```sql\n{ex['sql']}\n```"
                )
        return "\n\n".join(sections)


class RAGContextBuilder:
    """Indexes database metadata + query logs and builds anti-hallucination context windows."""

    def __init__(
        self,
        metadata: DatabaseMetadata,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        historical_queries_path: str | Path | None = None,
        max_context_tokens: int = 3200,
    ) -> None:
        self.metadata = metadata
        self.embedder = embedder
        self.vector_store = vector_store
        self.historical_queries_path = (
            Path(historical_queries_path) if historical_queries_path else None
        )
        self.max_context_tokens = max_context_tokens

    def index_all(self, clear_existing: bool = True) -> dict[str, int]:
        """Extract table schemas and historical query logs into the vector store."""
        if clear_existing:
            self.vector_store.clear()

        docs: list[VectorDocument] = []

        # 1. Index schema slices
        for table_name, table_meta in self.metadata.tables.items():
            emb_text = table_meta.to_embedding_text()
            vector = self.embedder.embed_document(emb_text, title=table_name)
            docs.append(
                VectorDocument(
                    doc_id=f"schema::{table_name}",
                    doc_type="schema",
                    text=table_meta.to_ddl_summary(),
                    embedding=vector,
                    metadata={
                        "table_name": table_name,
                        "row_count": table_meta.row_count,
                        "foreign_keys": [fk.ref_table for fk in table_meta.foreign_keys],
                    },
                )
            )

        schema_count = len(docs)

        # 2. Index historical NL <-> SQL few-shot logs
        example_count = 0
        if self.historical_queries_path and self.historical_queries_path.exists():
            raw_examples = json.loads(
                self.historical_queries_path.read_text(encoding="utf-8")
            )
            for item in raw_examples:
                doc_text = (
                    f"Question: {item['question']} | "
                    f"Tables: {', '.join(item.get('tables', []))} | "
                    f"Rule: {item.get('business_rule', '')} | "
                    f"SQL: {item['sql']}"
                )
                vector = self.embedder.embed_document(doc_text, title=item["id"])
                docs.append(
                    VectorDocument(
                        doc_id=f"few_shot::{item['id']}",
                        doc_type="few_shot",
                        text=item["sql"],
                        embedding=vector,
                        metadata={
                            "question": item["question"],
                            "sql": item["sql"],
                            "tables": item.get("tables", []),
                            "business_rule": item.get("business_rule", ""),
                        },
                    )
                )
                example_count += 1

        self.vector_store.upsert(
            docs,
            model_id=self.embedder.model_id,
            dimensions=self.embedder.dimensions,
        )
        return {
            "schema_documents": schema_count,
            "few_shot_documents": example_count,
            "total_indexed": len(docs),
        }

    def retrieve(
        self,
        question: str,
        top_k_tables: int = 4,
        top_k_examples: int = 3,
        expand_fk_hops: int = 1,
    ) -> PrecisionContext:
        """Retrieve relevant schema slices, expand FK neighbors, and enforce token budget."""
        if self.vector_store.count() == 0:
            self.index_all(clear_existing=False)

        q_vec = self.embedder.embed_query(question)

        schema_hits = self.vector_store.search(
            q_vec, top_k=top_k_tables, doc_type="schema"
        )
        few_shot_hits = self.vector_store.search(
            q_vec, top_k=top_k_examples, doc_type="few_shot"
        )

        primary_tables = [
            hit.metadata["table_name"]
            for hit in schema_hits
            if hit.metadata.get("table_name") in self.metadata.tables
        ]
        # Pull in tables explicitly referenced by the top matching few-shot example
        if few_shot_hits and few_shot_hits[0].score >= 0.35:
            for tbl in few_shot_hits[0].metadata.get("tables", []):
                if tbl in self.metadata.tables and tbl not in primary_tables:
                    primary_tables.append(tbl)

        expanded_tables = self.metadata.get_fk_neighbors(
            primary_tables, hops=expand_fk_hops
        )
        fk_added = [t for t in expanded_tables if t not in primary_tables]

        # Enforce token budget (~4 chars per token approximation)
        max_chars = self.max_context_tokens * 4
        ddl_blocks: list[str] = []
        used_chars = 0
        kept_tables: list[str] = []

        for tbl in expanded_tables:
            ddl = self.metadata.tables[tbl].to_ddl_summary()
            if used_chars + len(ddl) <= int(max_chars * 0.65) or not kept_tables:
                ddl_blocks.append(ddl)
                kept_tables.append(tbl)
                used_chars += len(ddl)

        kept_examples: list[dict[str, Any]] = []
        for hit in few_shot_hits:
            ex_entry = {
                "id": hit.doc_id,
                "question": hit.metadata["question"],
                "sql": hit.metadata["sql"],
                "tables": hit.metadata.get("tables", []),
                "business_rule": hit.metadata.get("business_rule", ""),
                "score": hit.score,
            }
            ex_len = len(ex_entry["question"]) + len(ex_entry["sql"]) + 100
            if used_chars + ex_len <= max_chars:
                kept_examples.append(ex_entry)
                used_chars += ex_len

        scores = {
            hit.metadata["table_name"]: hit.score
            for hit in schema_hits
            if "table_name" in hit.metadata
        }

        return PrecisionContext(
            question=question,
            dialect=self.metadata.dialect,
            retrieved_tables=kept_tables,
            fk_expanded_tables=[t for t in fk_added if t in kept_tables],
            schema_ddl="\n\n".join(ddl_blocks),
            few_shot_examples=kept_examples,
            estimated_tokens=max(1, used_chars // 4),
            scores=scores,
        )
