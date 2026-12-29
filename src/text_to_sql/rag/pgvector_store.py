"""Google Cloud SQL / AlloyDB for PostgreSQL pgvector RAG vector store."""

from __future__ import annotations

import json
from typing import Any

from text_to_sql.rag.vector_store import SearchHit, VectorDocument, VectorStore


class AlloyDBPgVectorStore(VectorStore):
    """Google Cloud SQL / AlloyDB for PostgreSQL vector store powered by pgvector HNSW cosine search."""

    def __init__(
        self,
        database_url: str,
        table_name: str = "text_to_sql_rag_vectors",
        connection_factory: Any | None = None,
    ) -> None:
        self.database_url = database_url
        self.table_name = table_name
        self._connection_factory = connection_factory

    def _connect(self) -> Any:
        if self._connection_factory is not None:
            return self._connection_factory()
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Install Cloud SQL / AlloyDB pgvector support with: "
                "pip install 'text-to-sql-google-agent[gcp]'"
            ) from exc
        return psycopg.connect(self.database_url)

    @staticmethod
    def _vec_literal(embedding: list[float]) -> str:
        return "[" + ",".join(f"{float(v):.6f}" for v in embedding) + "]"

    def _ensure_schema(self, cur: Any, dimensions: int) -> None:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self.table_name} (
                doc_id TEXT PRIMARY KEY,
                doc_type TEXT NOT NULL,
                model_id TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                embedding vector({int(dimensions)}) NOT NULL
            );
            """
        )
        cur.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_{self.table_name}_hnsw
            ON {self.table_name}
            USING hnsw (embedding vector_cosine_ops);
            """
        )

    def upsert(self, documents: list[VectorDocument], model_id: str, dimensions: int) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._ensure_schema(cur, dimensions)
                for doc in documents:
                    cur.execute(
                        f"""
                        INSERT INTO {self.table_name}
                            (doc_id, doc_type, model_id, content, metadata, embedding)
                        VALUES (%s, %s, %s, %s, %s::jsonb, %s::vector)
                        ON CONFLICT (doc_id) DO UPDATE SET
                            doc_type = EXCLUDED.doc_type,
                            model_id = EXCLUDED.model_id,
                            content = EXCLUDED.content,
                            metadata = EXCLUDED.metadata,
                            embedding = EXCLUDED.embedding;
                        """,
                        (
                            doc.doc_id,
                            doc.doc_type,
                            model_id,
                            doc.text,
                            json.dumps(doc.metadata),
                            self._vec_literal(doc.embedding),
                        ),
                    )
            conn.commit()
        return len(documents)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        doc_type: str | None = None,
    ) -> list[SearchHit]:
        vec = self._vec_literal(query_embedding)
        with self._connect() as conn:
            with conn.cursor() as cur:
                if doc_type is not None:
                    cur.execute(
                        f"""
                        SELECT doc_id, doc_type, content, metadata,
                               1 - (embedding <=> %s::vector) AS cosine_score
                        FROM {self.table_name}
                        WHERE doc_type = %s
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s;
                        """,
                        (vec, doc_type, vec, top_k),
                    )
                else:
                    cur.execute(
                        f"""
                        SELECT doc_id, doc_type, content, metadata,
                               1 - (embedding <=> %s::vector) AS cosine_score
                        FROM {self.table_name}
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s;
                        """,
                        (vec, vec, top_k),
                    )
                rows = cur.fetchall()

        hits: list[SearchHit] = []
        for doc_id, dtype, content, meta, score in rows:
            parsed_meta = json.loads(meta) if isinstance(meta, str) else dict(meta or {})
            hits.append(
                SearchHit(
                    doc_id=str(doc_id),
                    doc_type=str(dtype),
                    text=str(content),
                    score=round(float(score), 4),
                    metadata=parsed_meta,
                )
            )
        return hits

    def clear(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"DELETE FROM {self.table_name};")
            conn.commit()

    def count(self) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM {self.table_name};")
                row = cur.fetchone()
        return int(row[0] if row else 0)
