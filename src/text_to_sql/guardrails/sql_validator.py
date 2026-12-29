"""AST-powered SQL Guardrail Layer validating read-only permissions, syntax, and schema grounding."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


# Root statement AST types strictly allowed for read-only analytical queries
_ALLOWED_ROOT_TYPES = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
    exp.Subquery,
)

# Forbidden AST node names anywhere in the parsed syntax tree
_FORBIDDEN_NODE_NAMES = {
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "Create",
    "TruncateTable",
    "Merge",
    "Grant",
    "Revoke",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Copy",
    "LoadData",
    "Set",
    "Transaction",
    "Commit",
    "Rollback",
    "Use",
    "Into",
}

# Dangerous functions blocked to prevent DoS, file exfiltration, or RCE
_BLOCKED_FUNCTIONS = {
    "pg_sleep",
    "sleep",
    "load_extension",
    "xp_cmdshell",
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_stat_file",
    "lo_import",
    "lo_export",
    "dblink",
    "randomblob",
    "zeroblob",
}

# Sensitive system catalogs blocked by default
_BLOCKED_TABLES = {
    "sqlite_master",
    "sqlite_schema",
    "sqlite_temp_master",
    "pg_shadow",
    "pg_authid",
    "pg_user",
    "pg_roles",
    "user",
}

_FENCE_RE = re.compile(r"^```(?:sql)?\s*|\s*```$", re.IGNORECASE)


@dataclass
class GuardrailVerdict:
    """Result of AST read-only, syntax, and schema-grounding validation."""

    is_safe: bool
    sanitized_sql: str
    dialect: str
    referenced_tables: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    limit_injected: bool = False


class SQLGuardrail:
    """Validates LLM-generated SQL before it ever touches an enterprise database."""

    def __init__(
        self,
        allowed_schema: dict[str, set[str]] | None = None,
        dialect: str = "sqlite",
        max_rows: int = 500,
    ) -> None:
        self.allowed_schema = {
            t.lower(): {c.lower() for c in cols}
            for t, cols in (allowed_schema or {}).items()
        }
        self.dialect = dialect.lower()
        self.max_rows = max_rows

    def _clean_sql(self, raw_sql: str) -> str:
        cleaned = _FENCE_RE.sub("", raw_sql.strip()).strip()
        return cleaned

    def validate(self, raw_sql: str, dialect: str | None = None) -> GuardrailVerdict:
        """Parse and verify SQL for single-statement read-only safety and schema accuracy."""
        target_dialect = (dialect or self.dialect).lower()
        sql = self._clean_sql(raw_sql)
        errors: list[str] = []
        warnings: list[str] = []

        if not sql:
            return GuardrailVerdict(
                is_safe=False,
                sanitized_sql="",
                dialect=target_dialect,
                errors=["SQL query is empty."],
            )

        # Parse all statements to catch stacked-query injection (e.g., SELECT 1; DROP TABLE x)
        try:
            statements = [
                stmt for stmt in sqlglot.parse(sql, read=target_dialect) if stmt is not None
            ]
        except ParseError as exc:
            return GuardrailVerdict(
                is_safe=False,
                sanitized_sql=sql,
                dialect=target_dialect,
                errors=[f"SQL syntax error ({target_dialect}): {exc}"],
            )

        if len(statements) == 0:
            return GuardrailVerdict(
                is_safe=False,
                sanitized_sql=sql,
                dialect=target_dialect,
                errors=["No executable SQL statement found."],
            )

        if len(statements) > 1:
            return GuardrailVerdict(
                is_safe=False,
                sanitized_sql=sql,
                dialect=target_dialect,
                errors=[
                    f"Multi-statement SQL is forbidden ({len(statements)} statements detected)."
                ],
            )

        tree = statements[0]

        # 1. Verify root statement is strictly read-only
        if not isinstance(tree, _ALLOWED_ROOT_TYPES):
            errors.append(
                f"Only read-only SELECT/CTE/set queries are permitted; got '{type(tree).__name__}'."
            )

        # 2. Deep AST walk for forbidden mutations, DDL/DCL, and dangerous functions
        for node in tree.walk():
            node_name = type(node).__name__
            if node_name in _FORBIDDEN_NODE_NAMES:
                errors.append(f"Forbidden SQL operation detected in AST: {node_name}.")

            if isinstance(node, exp.Anonymous):
                fn_name = (node.name or "").lower()
                if fn_name in _BLOCKED_FUNCTIONS:
                    errors.append(f"Blocked unsafe SQL function: {fn_name}().")
            elif isinstance(node, exp.Func):
                fn_name = node.sql_name().lower()
                if fn_name in _BLOCKED_FUNCTIONS:
                    errors.append(f"Blocked unsafe SQL function: {fn_name}().")

        # 3. Extract CTE names so they are not flagged as unknown tables
        cte_names: set[str] = set()
        for cte in tree.find_all(exp.CTE):
            alias = cte.alias_or_name
            if alias:
                cte_names.add(alias.lower())

        # 4. Collect physical table references and alias -> table mappings
        referenced_tables: list[str] = []
        alias_to_table: dict[str, str] = {}

        for tbl in tree.find_all(exp.Table):
            tname = (tbl.name or "").lower()
            if not tname or tname in cte_names:
                continue
            if tname in _BLOCKED_TABLES:
                errors.append(f"Access to restricted system table '{tname}' is forbidden.")
            if tname not in referenced_tables:
                referenced_tables.append(tname)
            if self.allowed_schema and tname not in self.allowed_schema:
                errors.append(
                    f"Schema hallucination blocked: table '{tname}' does not exist in target schema."
                )
            alias = (tbl.alias or "").lower()
            if alias:
                alias_to_table[alias] = tname
            alias_to_table[tname] = tname

        # 5. Ground table-qualified columns against allowed schema
        if self.allowed_schema:
            for col in tree.find_all(exp.Column):
                qualifier = (col.table or "").lower()
                col_name = (col.name or "").lower()
                if not qualifier or not col_name or col_name == "*":
                    continue
                if qualifier in cte_names:
                    continue
                resolved_table = alias_to_table.get(qualifier)
                if resolved_table and resolved_table in self.allowed_schema:
                    if col_name not in self.allowed_schema[resolved_table]:
                        errors.append(
                            f"Schema hallucination blocked: column '{col_name}' not found on table '{resolved_table}'."
                        )

        # 6. Inject safe LIMIT if absent on outer query
        limit_injected = False
        if not errors and isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
            existing_limit = tree.args.get("limit")
            if existing_limit is None:
                tree = tree.limit(self.max_rows)
                limit_injected = True
                warnings.append(
                    f"Automatically applied safety cap: LIMIT {self.max_rows}."
                )
            else:
                # Cap overly large user-specified LIMIT values
                limit_expr = existing_limit.expression
                if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
                    requested_limit = int(limit_expr.this)
                    if requested_limit > self.max_rows:
                        tree = tree.limit(self.max_rows)
                        limit_injected = True
                        warnings.append(
                            f"Reduced LIMIT {requested_limit} to safety cap {self.max_rows}."
                        )

        sanitized_sql = tree.sql(dialect=target_dialect)
        return GuardrailVerdict(
            is_safe=len(errors) == 0,
            sanitized_sql=sanitized_sql,
            dialect=target_dialect,
            referenced_tables=referenced_tables,
            errors=errors,
            warnings=warnings,
            limit_injected=limit_injected,
        )
