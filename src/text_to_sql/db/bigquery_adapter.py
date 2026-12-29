"""Google BigQuery read-only connector and INFORMATION_SCHEMA metadata extractor."""

from __future__ import annotations

import time
from typing import Any

from text_to_sql.db.connector import QueryExecutionResult
from text_to_sql.db.metadata_extractor import (
    ColumnMetadata,
    DatabaseMetadata,
    ForeignKeyMetadata,
    TableMetadata,
)


class BigQueryConnector:
    """Executes validated read-only GoogleSQL queries on BigQuery with byte-scan cost caps."""

    def __init__(
        self,
        project_id: str,
        dataset: str,
        location: str = "US",
        max_rows: int = 500,
        maximum_bytes_billed: int = 1_000_000_000,  # 1 GB default safety cap
        client: Any | None = None,
    ) -> None:
        self.project_id = project_id
        self.dataset = dataset
        self.location = location
        self.max_rows = max_rows
        self.maximum_bytes_billed = maximum_bytes_billed
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google.cloud import bigquery  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Install BigQuery support with: pip install 'text-to-sql-google-agent[gcp]'"
            ) from exc
        self._client = bigquery.Client(project=self.project_id, location=self.location)
        return self._client

    def dry_run_bytes(self, sql: str) -> int:
        """Estimate bytes processed via BigQuery dry-run before incurring scan costs."""
        client = self._get_client()
        try:
            from google.cloud import bigquery  # type: ignore[import-not-found]

            job_config = bigquery.QueryJobConfig(
                dry_run=True,
                use_query_cache=False,
                default_dataset=f"{self.project_id}.{self.dataset}",
            )
        except ImportError:
            job_config = {"dry_run": True}

        job = client.query(sql, job_config=job_config)
        return int(getattr(job, "total_bytes_processed", 0) or 0)

    def execute_readonly(self, sql: str) -> QueryExecutionResult:
        """Execute a validated read-only BigQuery SQL query with maximum_bytes_billed protection."""
        client = self._get_client()
        start = time.perf_counter()
        try:
            from google.cloud import bigquery  # type: ignore[import-not-found]

            job_config = bigquery.QueryJobConfig(
                maximum_bytes_billed=self.maximum_bytes_billed,
                default_dataset=f"{self.project_id}.{self.dataset}",
                use_query_cache=True,
            )
        except ImportError:
            job_config = {"maximum_bytes_billed": self.maximum_bytes_billed}

        job = client.query(sql, job_config=job_config)
        result_iter = job.result(max_results=self.max_rows + 1)
        raw_rows = [dict(row) for row in result_iter]
        truncated = len(raw_rows) > self.max_rows
        rows = raw_rows[: self.max_rows]
        columns = list(rows[0].keys()) if rows else [
            field.name for field in getattr(result_iter, "schema", [])
        ]
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return QueryExecutionResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            execution_ms=elapsed_ms,
            dialect="bigquery",
        )


class BigQueryMetadataExtractor:
    """Extracts BigQuery dataset schemas and foreign keys from INFORMATION_SCHEMA."""

    def __init__(
        self,
        project_id: str,
        dataset: str,
        location: str = "US",
        client: Any | None = None,
    ) -> None:
        self.project_id = project_id
        self.dataset = dataset
        self.location = location
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google.cloud import bigquery  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Install BigQuery support with: pip install 'text-to-sql-google-agent[gcp]'"
            ) from exc
        self._client = bigquery.Client(project=self.project_id, location=self.location)
        return self._client

    def extract(self) -> DatabaseMetadata:
        """Introspect BigQuery INFORMATION_SCHEMA.COLUMNS and KEY_COLUMN_USAGE."""
        client = self._get_client()
        fq_dataset = f"`{self.project_id}.{self.dataset}`"

        col_query = f"""
        SELECT table_name, column_name, data_type, is_nullable
        FROM {fq_dataset}.INFORMATION_SCHEMA.COLUMNS
        ORDER BY table_name, ordinal_position
        """
        col_rows = list(client.query(col_query).result())

        tables_cols: dict[str, list[ColumnMetadata]] = {}
        for r in col_rows:
            tname = str(r["table_name"])
            tables_cols.setdefault(tname, []).append(
                ColumnMetadata(
                    name=str(r["column_name"]),
                    data_type=str(r["data_type"]),
                    nullable=str(r.get("is_nullable", "YES")).upper() == "YES",
                )
            )

        tables: dict[str, TableMetadata] = {}
        adjacency: dict[str, set[str]] = {}
        for tname, cols in tables_cols.items():
            tables[tname] = TableMetadata(
                name=tname,
                description=f"Google BigQuery table `{self.project_id}.{self.dataset}.{tname}`.",
                columns=cols,
                foreign_keys=[],
            )
            adjacency[tname] = set()

        # Optional foreign-key discovery (BigQuery supports PRIMARY/FOREIGN KEY metadata constraints)
        fk_query = f"""
        SELECT
            kcu.table_name,
            kcu.column_name,
            ccu.table_name AS ref_table,
            ccu.column_name AS ref_column
        FROM {fq_dataset}.INFORMATION_SCHEMA.TABLE_CONSTRAINTS tc
        JOIN {fq_dataset}.INFORMATION_SCHEMA.KEY_COLUMN_USAGE kcu
          ON tc.constraint_name = kcu.constraint_name
        JOIN {fq_dataset}.INFORMATION_SCHEMA.CONSTRAINT_COLUMN_USAGE ccu
          ON tc.constraint_name = ccu.constraint_name
        WHERE tc.constraint_type = 'FOREIGN KEY'
        """
        try:
            for r in client.query(fk_query).result():
                tname = str(r["table_name"])
                ref_table = str(r["ref_table"])
                if tname in tables:
                    tables[tname].foreign_keys.append(
                        ForeignKeyMetadata(
                            column=str(r["column_name"]),
                            ref_table=ref_table,
                            ref_column=str(r["ref_column"]),
                        )
                    )
                    adjacency.setdefault(tname, set()).add(ref_table)
                    adjacency.setdefault(ref_table, set()).add(tname)
        except Exception:
            # Older datasets without constraint metadata still return full table/column schemas
            pass

        return DatabaseMetadata(
            dialect="bigquery",
            tables=tables,
            adjacency=adjacency,
        )
