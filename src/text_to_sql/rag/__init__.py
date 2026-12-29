"""RAG embeddings, vector store, and precision SQL context-window builder."""

from text_to_sql.rag.context_builder import PrecisionContext, RAGContextBuilder
from text_to_sql.rag.embeddings import (
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    LocalHybridEmbeddingProvider,
    build_embedding_provider,
)
from text_to_sql.rag.vector_store import (
    LocalVectorStore,
    QdrantVectorStore,
    SearchHit,
    VectorDocument,
    VectorStore,
    build_vector_store,
)

__all__ = [
    "EmbeddingProvider",
    "GeminiEmbeddingProvider",
    "LocalHybridEmbeddingProvider",
    "LocalVectorStore",
    "PrecisionContext",
    "QdrantVectorStore",
    "RAGContextBuilder",
    "SearchHit",
    "VectorDocument",
    "VectorStore",
    "build_embedding_provider",
    "build_vector_store",
]
