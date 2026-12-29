"""Read-only database execution connector for SQLite and PostgreSQL."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class QueryExecutionResult:
    """Structured output of a validated read-only SQL query."""

    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    execution_ms: float
    dialect: str


class DatabaseConnector:
    """Enforces read-only, time-bounded SQL execution against enterprise databases."""

    def __init__(
        self,
        dialect: str = "sqlite",
        db_path: str | Path | None = None,
        database_url: str | None = None,
        max_rows: int = 500,
        timeout_seconds: int = 15,
    ) -> None:
        self.dialect = dialect.lower()
        self.db_path = Path(db_path) if db_path else None
        self.database_url = database_url
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds

    def execute_readonly(self, sql: str) -> QueryExecutionResult:
        """Execute a pre-validated SQL SELECT query with read-only connection settings."""
        if self.dialect == "sqlite":
            return self._execute_sqlite(sql)
        if self.dialect in ("postgres", "postgresql"):
            return self._execute_postgres(sql)
        raise NotImplementedError(
            f"Direct execution for dialect '{self.dialect}' requires installing its "
            "SQLAlchemy driver; configure DB_DIALECT=sqlite or postgres."
        )

    def _execute_sqlite(self, sql: str) -> QueryExecutionResult:
        if not self.db_path or not self.db_path.exists():
            raise FileNotFoundError(
                f"SQLite database not found at '{self.db_path}'. "
                "Run seed_enterprise_db() to initialize the demo warehouse."
            )

        uri = f"file:{self.db_path.resolve()}?mode=ro"
        start = time.perf_counter()
        deadline = start + self.timeout_seconds

        conn = sqlite3.connect(uri, uri=True, timeout=self.timeout_seconds)
        conn.row_factory = sqlite3.Row

        def _progress_handler() -> int:
            # Return non-zero to abort long-running queries
            return 1 if time.perf_counter() > deadline else 0

        try:
            conn.execute("PRAGMA query_only = ON;")
            conn.set_progress_handler(_progress_handler, 10_000)
            cursor = conn.execute(sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            fetched = cursor.fetchmany(self.max_rows + 1)
            truncated = len(fetched) > self.max_rows
            rows = [dict(row) for row in fetched[: self.max_rows]]
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return QueryExecutionResult(
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=truncated,
                execution_ms=elapsed_ms,
                dialect=self.dialect,
            )
        finally:
            conn.close()

    def _execute_postgres(self, sql: str) -> QueryExecutionResult:
        if not self.database_url:
            raise ValueError("DATABASE_URL must be configured for PostgreSQL execution.")
        try:
            import psycopg  # type: ignore[import-not-found]
            from psycopg.rows import dict_row  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Install PostgreSQL support with: pip install 'text-to-sql-google-agent[postgres]'"
            ) from exc

        start = time.perf_counter()
        timeout_ms = int(self.timeout_seconds * 1000)
        with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
            conn.read_only = True
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL statement_timeout = {timeout_ms};")
                cur.execute(sql)
                columns = [desc.name for desc in (cur.description or [])]
                fetched = cur.fetchmany(self.max_rows + 1)
                truncated = len(fetched) > self.max_rows
                rows = [dict(r) for r in fetched[: self.max_rows]]
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return QueryExecutionResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            execution_ms=elapsed_ms,
            dialect="postgres",
        )
