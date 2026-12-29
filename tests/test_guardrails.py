"""Unit tests for the sqlglot AST SQLGuardrail layer."""

from text_to_sql.guardrails.sql_validator import SQLGuardrail

SAMPLE_SCHEMA = {
    "regions": {"region_id", "region_name", "currency"},
    "customers": {"customer_id", "company_name", "region_id", "tier"},
    "orders": {"order_id", "customer_id", "order_date", "status", "total_amount_usd"},
}


def test_allows_valid_cte_and_injects_limit():
    guard = SQLGuardrail(allowed_schema=SAMPLE_SCHEMA, dialect="sqlite", max_rows=200)
    sql = """
    WITH completed AS (
        SELECT customer_id, total_amount_usd FROM orders WHERE status = 'completed'
    )
    SELECT c.company_name, SUM(completed.total_amount_usd) AS spend
    FROM customers c
    JOIN completed ON c.customer_id = completed.customer_id
    GROUP BY c.company_name
    ORDER BY spend DESC
    """
    verdict = guard.validate(sql)
    assert verdict.is_safe is True
    assert verdict.limit_injected is True
    assert "LIMIT 200" in verdict.sanitized_sql.upper()
    assert set(verdict.referenced_tables) == {"orders", "customers"}


def test_caps_excessive_limit():
    guard = SQLGuardrail(allowed_schema=SAMPLE_SCHEMA, dialect="sqlite", max_rows=100)
    verdict = guard.validate("SELECT * FROM orders LIMIT 99999")
    assert verdict.is_safe is True
    assert verdict.limit_injected is True
    assert "LIMIT 100" in verdict.sanitized_sql.upper()


def test_blocks_dml_ddl_and_stacked_statements():
    guard = SQLGuardrail(allowed_schema=SAMPLE_SCHEMA, dialect="sqlite")
    malicious_queries = [
        "DROP TABLE orders;",
        "DELETE FROM customers WHERE customer_id = 1;",
        "UPDATE orders SET total_amount_usd = 0;",
        "INSERT INTO regions VALUES (9, 'Mars', 'USD');",
        "SELECT * FROM orders; DROP TABLE customers;",
        "PRAGMA writable_schema = ON;",
    ]
    for q in malicious_queries:
        verdict = guard.validate(q)
        assert verdict.is_safe is False, f"Expected guardrail to block: {q}"
        assert len(verdict.errors) >= 1


def test_blocks_dangerous_functions_and_system_tables():
    guard = SQLGuardrail(allowed_schema=SAMPLE_SCHEMA, dialect="postgres")
    v1 = guard.validate("SELECT pg_sleep(10) FROM orders;", dialect="postgres")
    assert v1.is_safe is False
    assert any("pg_sleep" in e for e in v1.errors)

    guard_sqlite = SQLGuardrail(allowed_schema=SAMPLE_SCHEMA, dialect="sqlite")
    v2 = guard_sqlite.validate("SELECT * FROM sqlite_master;", dialect="sqlite")
    assert v2.is_safe is False


def test_blocks_schema_hallucinations():
    guard = SQLGuardrail(allowed_schema=SAMPLE_SCHEMA, dialect="sqlite")
    v_table = guard.validate("SELECT * FROM phantom_invoices;")
    assert v_table.is_safe is False
    assert any("phantom_invoices" in e for e in v_table.errors)

    v_col = guard.validate("SELECT o.nonexistent_col FROM orders o;")
    assert v_col.is_safe is False
    assert any("nonexistent_col" in e for e in v_col.errors)
