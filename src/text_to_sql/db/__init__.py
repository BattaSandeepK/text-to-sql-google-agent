"""Enterprise database connectivity (BigQuery, Cloud SQL PostgreSQL, SQLite) and metadata extraction."""

from text_to_sql.db.bigquery_adapter import (
    BigQueryConnector,
    BigQueryMetadataExtractor,
)
from text_to_sql.db.connector import DatabaseConnector, QueryExecutionResult
from text_to_sql.db.metadata_extractor import (
    ColumnMetadata,
    DatabaseMetadata,
    ForeignKeyMetadata,
    MetadataExtractor,
    TableMetadata,
)

__all__ = [
    "BigQueryConnector",
    "BigQueryMetadataExtractor",
    "ColumnMetadata",
    "DatabaseConnector",
    "DatabaseMetadata",
    "ForeignKeyMetadata",
    "MetadataExtractor",
    "QueryExecutionResult",
    "TableMetadata",
]
