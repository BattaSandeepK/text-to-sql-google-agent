"""Tests for metadata extraction, vector indexing, FK expansion, and RAG retrieval."""

from pathlib import Path

from text_to_sql.db.metadata_extractor import MetadataExtractor
from text_to_sql.db.seed_enterprise_db import seed_enterprise_db
from text_to_sql.rag.context_builder import RAGContextBuilder
from text_to_sql.rag.embeddings import LocalHybridEmbeddingProvider
from text_to_sql.rag.vector_store import LocalVectorStore


def test_metadata_extraction_and_rag_retrieval(tmp_path: Path):
    db_path = tmp_path / "enterprise.db"
    hist_path = tmp_path / "historical_queries.json"
    idx_path = tmp_path / "vector_index.json"

    seed_enterprise_db(db_path=db_path, historical_queries_path=hist_path, overwrite=True)

    metadata = MetadataExtractor(dialect="sqlite", db_path=db_path).extract()
    assert len(metadata.tables) == 9
    assert "orders" in metadata.tables
    assert "regions" in metadata.adjacency["customers"]

    embedder = LocalHybridEmbeddingProvider(dimensions=256)
    store = LocalVectorStore(index_path=idx_path)
    rag = RAGContextBuilder(
        metadata=metadata,
        embedder=embedder,
        vector_store=store,
        historical_queries_path=hist_path,
        max_context_tokens=2000,
    )
    stats = rag.index_all()
    assert stats["schema_documents"] == 9
    assert stats["few_shot_documents"] == 10
    assert store.count() == 19

    ctx = rag.retrieve("What is the total completed revenue by region?", top_k_tables=3, top_k_examples=3)
    assert "orders" in ctx.retrieved_tables
    assert "regions" in ctx.retrieved_tables
    assert len(ctx.few_shot_examples) >= 1
    assert ctx.estimated_tokens <= 2000
    assert "CREATE TABLE orders" in ctx.render_prompt_block()

    support_ctx = rag.retrieve("What is the average support ticket resolution time by severity?")
    assert "support_tickets" in support_ctx.retrieved_tables
