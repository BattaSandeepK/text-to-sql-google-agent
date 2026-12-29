"""Live database metadata extractor for RAG schema slicing and join-graph expansion."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ColumnMetadata:
    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False
    sample_values: list[str] = field(default_factory=list)


@dataclass
class ForeignKeyMetadata:
    column: str
    ref_table: str
    ref_column: str


@dataclass
class TableMetadata:
    name: str
    description: str
    columns: list[ColumnMetadata]
    foreign_keys: list[ForeignKeyMetadata] = field(default_factory=list)
    row_count: int = 0

    def to_ddl_summary(self) -> str:
        """Render a compact, token-efficient DDL-style schema slice for LLM prompts."""
        col_lines: list[str] = []
        for col in self.columns:
            flags: list[str] = []
            if col.primary_key:
                flags.append("PK")
            if not col.nullable:
                flags.append("NOT NULL")
            flag_str = f" [{' '.join(flags)}]" if flags else ""
            sample_str = ""
            if col.sample_values:
                joined = ", ".join(repr(v) for v in col.sample_values[:5])
                sample_str = f"  -- e.g. {joined}"
            col_lines.append(f"  {col.name} {col.data_type}{flag_str}{sample_str}")

        fk_lines = [
            f"  FOREIGN KEY ({fk.column}) REFERENCES {fk.ref_table}({fk.ref_column})"
            for fk in self.foreign_keys
        ]
        body = ",\n".join(col_lines + fk_lines)
        header = f"-- Table: {self.name} (~{self.row_count} rows) | {self.description}"
        return f"{header}\nCREATE TABLE {self.name} (\n{body}\n);"

    def to_embedding_text(self) -> str:
        """Rich semantic representation for dense + lexical vector indexing."""
        cols = ", ".join(f"{c.name} ({c.data_type})" for c in self.columns)
        fks = ", ".join(
            f"{self.name}.{fk.column} -> {fk.ref_table}.{fk.ref_column}"
            for fk in self.foreign_keys
        )
        samples = "; ".join(
            f"{c.name}: {', '.join(c.sample_values[:4])}"
            for c in self.columns
            if c.sample_values
        )
        return (
            f"title: table {self.name} | text: {self.description}. "
            f"Columns: {cols}. "
            f"Relationships: {fks or 'none'}. "
            f"Sample values: {samples or 'n/a'}."
        )


@dataclass
class DatabaseMetadata:
    dialect: str
    tables: dict[str, TableMetadata]
    adjacency: dict[str, set[str]] = field(default_factory=dict)

    def get_fk_neighbors(self, table_names: list[str], hops: int = 1) -> list[str]:
        """Expand retrieved tables across foreign-key edges to preserve join paths."""
        visited: list[str] = list(table_names)
        seen = set(table_names)
        frontier = list(table_names)
        for _ in range(hops):
            next_frontier: list[str] = []
            for table in frontier:
                for neighbor in sorted(self.adjacency.get(table, set())):
                    if neighbor not in seen and neighbor in self.tables:
                        seen.add(neighbor)
                        visited.append(neighbor)
                        next_frontier.append(neighbor)
            frontier = next_frontier
        return visited

    def allowed_tables_and_columns(self) -> dict[str, set[str]]:
        """Map lowercase table name -> set of lowercase column names for AST grounding."""
        return {
            tname.lower(): {c.name.lower() for c in tmeta.columns}
            for tname, tmeta in self.tables.items()
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata for REST API schema inspection."""
        return {
            "dialect": self.dialect,
            "table_count": len(self.tables),
            "tables": [
                {
                    "name": t.name,
                    "description": t.description,
                    "row_count": t.row_count,
                    "columns": [
                        {
                            "name": c.name,
                            "data_type": c.data_type,
                            "nullable": c.nullable,
                            "primary_key": c.primary_key,
                            "sample_values": c.sample_values,
                        }
                        for c in t.columns
                    ],
                    "foreign_keys": [
                        {
                            "column": fk.column,
                            "ref_table": fk.ref_table,
                            "ref_column": fk.ref_column,
                        }
                        for fk in t.foreign_keys
                    ],
                }
                for t in self.tables.values()
            ],
        }


DEFAULT_TABLE_DESCRIPTIONS: dict[str, str] = {
    "regions": "Geographic sales territories, regional headquarters, and currency codes.",
    "departments": "Internal enterprise departments and annual operating budgets.",
    "employees": "Sales representatives, engineers, and support staff assigned to departments and regions.",
    "customers": "Enterprise and mid-market customer accounts, industry verticals, tiers, and signup dates.",
    "products": "Cloud software, AI platform SKUs, unit list prices, and product categories.",
    "orders": "Customer purchase orders with order dates, statuses, discounts, and total USD amounts.",
    "order_items": "Line-item breakdown of products, quantities, and unit prices within each order.",
    "support_tickets": "Customer technical support incidents with severity, SLA resolution hours, and status.",
    "revenue_targets": "Quarterly regional revenue quotas and target bookings for performance tracking.",
}


class MetadataExtractor:
    """Introspects database catalogs into structured TableMetadata and FK graphs."""

    def __init__(
        self,
        dialect: str = "sqlite",
        db_path: str | Path | None = None,
        database_url: str | None = None,
        table_descriptions: dict[str, str] | None = None,
    ) -> None:
        self.dialect = dialect.lower()
        self.db_path = Path(db_path) if db_path else None
        self.database_url = database_url
        self.table_descriptions = {
            **DEFAULT_TABLE_DESCRIPTIONS,
            **(table_descriptions or {}),
        }

    def extract(self) -> DatabaseMetadata:
        if self.dialect == "sqlite":
            return self._extract_sqlite()
        if self.dialect in ("postgres", "postgresql"):
            return self._extract_postgres()
        raise NotImplementedError(f"Metadata extraction not implemented for '{self.dialect}'.")

    def _extract_sqlite(self) -> DatabaseMetadata:
        if not self.db_path or not self.db_path.exists():
            raise FileNotFoundError(f"SQLite database not found at '{self.db_path}'.")

        uri = f"file:{self.db_path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        tables: dict[str, TableMetadata] = {}
        adjacency: dict[str, set[str]] = defaultdict(set)

        try:
            table_rows = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            ).fetchall()

            for (table_name,) in table_rows:
                row_count = conn.execute(f'SELECT COUNT(*) FROM "{table_name}";').fetchone()[0]

                pragma_cols = conn.execute(f'PRAGMA table_info("{table_name}");').fetchall()
                columns: list[ColumnMetadata] = []
                for _, col_name, col_type, notnull, _, pk in pragma_cols:
                    sample_values: list[str] = []
                    # Collect up to 5 low-cardinality categorical sample values for text columns
                    if "TEXT" in (col_type or "").upper() or "CHAR" in (col_type or "").upper():
                        distinct_cnt = conn.execute(
                            f'SELECT COUNT(DISTINCT "{col_name}") FROM "{table_name}" '
                            f'WHERE "{col_name}" IS NOT NULL;'
                        ).fetchone()[0]
                        if 0 < distinct_cnt <= 12:
                            vals = conn.execute(
                                f'SELECT DISTINCT "{col_name}" FROM "{table_name}" '
                                f'WHERE "{col_name}" IS NOT NULL ORDER BY "{col_name}" LIMIT 5;'
                            ).fetchall()
                            sample_values = [str(v[0]) for v in vals]

                    columns.append(
                        ColumnMetadata(
                            name=col_name,
                            data_type=col_type or "TEXT",
                            nullable=not bool(notnull),
                            primary_key=bool(pk),
                            sample_values=sample_values,
                        )
                    )

                pragma_fks = conn.execute(
                    f'PRAGMA foreign_key_list("{table_name}");'
                ).fetchall()
                foreign_keys: list[ForeignKeyMetadata] = []
                for fk_row in pragma_fks:
                    ref_table, from_col, to_col = fk_row[2], fk_row[3], fk_row[4]
                    foreign_keys.append(
                        ForeignKeyMetadata(
                            column=from_col,
                            ref_table=ref_table,
                            ref_column=to_col,
                        )
                    )
                    adjacency[table_name].add(ref_table)
                    adjacency[ref_table].add(table_name)

                tables[table_name] = TableMetadata(
                    name=table_name,
                    description=self.table_descriptions.get(
                        table_name, f"Enterprise table storing {table_name} records."
                    ),
                    columns=columns,
                    foreign_keys=foreign_keys,
                    row_count=int(row_count),
                )
        finally:
            conn.close()

        return DatabaseMetadata(
            dialect=self.dialect,
            tables=tables,
            adjacency=dict(adjacency),
        )

    def _extract_postgres(self) -> DatabaseMetadata:
        if not self.database_url:
            raise ValueError("DATABASE_URL must be set for PostgreSQL metadata extraction.")
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Install PostgreSQL support with: pip install 'text-to-sql-google-agent[postgres]'"
            ) from exc

        tables: dict[str, TableMetadata] = {}
        adjacency: dict[str, set[str]] = defaultdict(set)

        with psycopg.connect(self.database_url) as conn:
            conn.read_only = True
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT table_name
                    FROM information_schema.tables
                    WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
                    ORDER BY table_name;
                    """
                )
                table_names = [r[0] for r in cur.fetchall()]

                for table_name in table_names:
                    cur.execute(
                        """
                        SELECT column_name, data_type, is_nullable
                        FROM information_schema.columns
                        WHERE table_schema = 'public' AND table_name = %s
                        ORDER BY ordinal_position;
                        """,
                        (table_name,),
                    )
                    cols = [
                        ColumnMetadata(
                            name=r[0],
                            data_type=r[1].upper(),
                            nullable=(r[2] == "YES"),
                        )
                        for r in cur.fetchall()
                    ]
                    cur.execute(
                        """
                        SELECT kcu.column_name, ccu.table_name, ccu.column_name
                        FROM information_schema.table_constraints AS tc
                        JOIN information_schema.key_column_usage AS kcu
                          ON tc.constraint_name = kcu.constraint_name
                        JOIN information_schema.constraint_column_usage AS ccu
                          ON ccu.constraint_name = tc.constraint_name
                        WHERE tc.constraint_type = 'FOREIGN KEY'
                          AND tc.table_schema = 'public'
                          AND tc.table_name = %s;
                        """,
                        (table_name,),
                    )
                    fks = []
                    for col, ref_table, ref_col in cur.fetchall():
                        fks.append(ForeignKeyMetadata(col, ref_table, ref_col))
                        adjacency[table_name].add(ref_table)
                        adjacency[ref_table].add(table_name)

                    tables[table_name] = TableMetadata(
                        name=table_name,
                        description=self.table_descriptions.get(
                            table_name, f"PostgreSQL table {table_name}."
                        ),
                        columns=cols,
                        foreign_keys=fks,
                    )

        return DatabaseMetadata(
            dialect="postgres",
            tables=tables,
            adjacency=dict(adjacency),
        )
