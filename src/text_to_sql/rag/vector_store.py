"""Vector store abstractions supporting local persistence and production Qdrant on AKS/GKE."""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from text_to_sql.config import Settings


@dataclass
class VectorDocument:
    doc_id: str
    doc_type: str  # "schema" | "few_shot"
    text: str
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    doc_id: str
    doc_type: str
    text: str
    score: float
    metadata: dict[str, Any]


class VectorStore(ABC):
    """Idempotent vector index interface with metadata filtering."""

    @abstractmethod
    def upsert(self, documents: list[VectorDocument], model_id: str, dimensions: int) -> int:
        """Insert or update documents in the vector index."""

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        doc_type: str | None = None,
    ) -> list[SearchHit]:
        """Return top-K nearest neighbors ordered by cosine similarity."""

    @abstractmethod
    def clear(self) -> None:
        """Reset all indexed vectors."""

    @abstractmethod
    def count(self) -> int:
        """Return total indexed document count."""


class LocalVectorStore(VectorStore):
    """NumPy cosine-similarity vector index backed by a JSON artifact on disk."""

    def __init__(self, index_path: str | Path | None = None) -> None:
        self.index_path = Path(index_path) if index_path else None
        self.model_id: str = ""
        self.dimensions: int = 0
        self._docs: dict[str, VectorDocument] = {}
        if self.index_path and self.index_path.exists():
            self._load()

    def upsert(self, documents: list[VectorDocument], model_id: str, dimensions: int) -> int:
        if self.model_id and (self.model_id != model_id or self.dimensions != dimensions):
            # Guard against mixing incompatible embedding spaces
            self._docs.clear()
        self.model_id = model_id
        self.dimensions = dimensions
        for doc in documents:
            self._docs[doc.doc_id] = doc
        self._save()
        return len(documents)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        doc_type: str | None = None,
    ) -> list[SearchHit]:
        candidates = [
            d for d in self._docs.values() if doc_type is None or d.doc_type == doc_type
        ]
        if not candidates or top_k <= 0:
            return []

        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0.0:
            q = q / q_norm

        matrix = np.asarray([d.embedding for d in candidates], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        matrix = matrix / norms
        scores = matrix @ q

        order = np.argsort(-scores)[:top_k]
        return [
            SearchHit(
                doc_id=candidates[int(i)].doc_id,
                doc_type=candidates[int(i)].doc_type,
                text=candidates[int(i)].text,
                score=round(float(scores[int(i)]), 4),
                metadata=candidates[int(i)].metadata,
            )
            for i in order
        ]

    def clear(self) -> None:
        self._docs.clear()
        self._save()

    def count(self) -> int:
        return len(self._docs)

    def _save(self) -> None:
        if not self.index_path:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": self.model_id,
            "dimensions": self.dimensions,
            "documents": [
                {
                    "doc_id": d.doc_id,
                    "doc_type": d.doc_type,
                    "text": d.text,
                    "embedding": d.embedding,
                    "metadata": d.metadata,
                }
                for d in self._docs.values()
            ],
        }
        self.index_path.write_text(json.dumps(payload), encoding="utf-8")

    def _load(self) -> None:
        if not self.index_path or not self.index_path.exists():
            return
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.model_id = data.get("model_id", "")
        self.dimensions = int(data.get("dimensions", 0))
        self._docs = {
            item["doc_id"]: VectorDocument(
                doc_id=item["doc_id"],
                doc_type=item["doc_type"],
                text=item["text"],
                embedding=item["embedding"],
                metadata=item.get("metadata", {}),
            )
            for item in data.get("documents", [])
        }


class QdrantVectorStore(VectorStore):
    """Production Qdrant vector database client for AKS/GKE Kubernetes clusters."""

    def __init__(self, url: str, collection_name: str = "text_to_sql_rag") -> None:
        try:
            from qdrant_client import QdrantClient  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Install Qdrant support with: pip install 'text-to-sql-google-agent[qdrant]'"
            ) from exc

        self._client = QdrantClient(url=url)
        self.collection_name = collection_name

    def _ensure_collection(self, dimensions: int) -> None:
        from qdrant_client.http import models  # type: ignore[import-not-found]

        existing = [c.name for c in self._client.get_collections().collections]
        if self.collection_name not in existing:
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=dimensions, distance=models.Distance.COSINE
                ),
            )

    def upsert(self, documents: list[VectorDocument], model_id: str, dimensions: int) -> int:
        from qdrant_client.http import models  # type: ignore[import-not-found]

        self._ensure_collection(dimensions)
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, d.doc_id)),
                vector=d.embedding,
                payload={
                    "doc_id": d.doc_id,
                    "doc_type": d.doc_type,
                    "text": d.text,
                    "model_id": model_id,
                    "metadata": d.metadata,
                },
            )
            for d in documents
        ]
        self._client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        doc_type: str | None = None,
    ) -> list[SearchHit]:
        from qdrant_client.http import models  # type: ignore[import-not-found]

        query_filter = None
        if doc_type is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_type",
                        match=models.MatchValue(value=doc_type),
                    )
                ]
            )
        results = self._client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            query_filter=query_filter,
            limit=top_k,
        )
        return [
            SearchHit(
                doc_id=str(r.payload["doc_id"]),
                doc_type=str(r.payload["doc_type"]),
                text=str(r.payload["text"]),
                score=round(float(r.score), 4),
                metadata=dict(r.payload.get("metadata", {})),
            )
            for r in results
        ]

    def clear(self) -> None:
        existing = [c.name for c in self._client.get_collections().collections]
        if self.collection_name in existing:
            self._client.delete_collection(collection_name=self.collection_name)

    def count(self) -> int:
        info = self._client.get_collection(self.collection_name)
        return int(info.points_count or 0)


def build_vector_store(settings: Settings) -> VectorStore:
    """Instantiate AlloyDB/Cloud SQL pgvector, Qdrant, or LocalVectorStore according to configuration."""
    if settings.vector_store_backend == "pgvector":
        from text_to_sql.rag.pgvector_store import AlloyDBPgVectorStore

        if not settings.pgvector_database_url and not settings.database_url:
            raise ValueError(
                "PGVECTOR_DATABASE_URL (or DATABASE_URL) must be set when VECTOR_STORE_BACKEND=pgvector."
            )
        return AlloyDBPgVectorStore(
            database_url=settings.pgvector_database_url or settings.database_url or "",
            table_name=settings.pgvector_table_name,
        )
    if settings.vector_store_backend == "qdrant":
        return QdrantVectorStore(
            url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
        )
    return LocalVectorStore(index_path=settings.resolve_path(settings.vector_index_path))
