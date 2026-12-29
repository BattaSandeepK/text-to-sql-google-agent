"""Google Antigravity SDK lifecycle hooks and deny-by-default production safety policies."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from google.antigravity import types
from google.antigravity.hooks import hooks, policy

from text_to_sql.agents.tools import RunExecutionState
from text_to_sql.guardrails.sql_validator import SQLGuardrail

logger = logging.getLogger(__name__)

# Strict production allowlist: ONLY Text-to-SQL domain tools + subagent orchestration
ALLOWED_AGENT_TOOLS = (
    "retrieve_schema_and_examples",
    "validate_sql_query",
    "execute_readonly_sql",
    "record_query_feedback",
    "start_subagent",
    "finish",
)


def build_production_policies() -> list[policy.Policy]:
    """Deny-by-default safety policies blocking shell, filesystem, and unapproved tools."""
    policies: list[policy.Policy] = [
        policy.deny_all(),
        policy.deny("run_command"),
        policy.deny("create_file"),
        policy.deny("edit_file"),
    ]
    for tool_name in ALLOWED_AGENT_TOOLS:
        policies.append(policy.allow(tool_name))
    return policies


def build_guardrail_and_audit_hooks(
    guardrail: SQLGuardrail,
    state: RunExecutionState,
) -> list[Any]:
    """Build defense-in-depth Antigravity lifecycle hooks for SQL gating and audit logging."""

    @hooks.pre_tool_call_decide
    async def enforce_sql_guardrail_hook(data: types.ToolCall) -> types.HookResult:
        """Independently intercept execute_readonly_sql and deny unsafe SQL before execution."""
        tool_name = getattr(data, "name", "")
        args = getattr(data, "args", None) or getattr(data, "arguments", None) or {}
        timestamp = datetime.now(timezone.utc).isoformat()

        if tool_name == "execute_readonly_sql":
            candidate_sql = str(args.get("sql", ""))
            dialect = str(args.get("dialect", guardrail.dialect))
            verdict = guardrail.validate(candidate_sql, dialect=dialect)
            state.audit_events.append(
                {
                    "timestamp": timestamp,
                    "event": "pre_tool_guardrail",
                    "tool": tool_name,
                    "allowed": verdict.is_safe,
                    "errors": verdict.errors,
                }
            )
            if not verdict.is_safe:
                logger.warning("Pre-tool hook blocked unsafe SQL: %s", verdict.errors)
                return types.HookResult(allow=False)

        state.audit_events.append(
            {
                "timestamp": timestamp,
                "event": "pre_tool_allow",
                "tool": tool_name,
                "allowed": True,
            }
        )
        return types.HookResult(allow=True)

    @hooks.post_tool_call
    async def audit_post_tool_hook(data: Any) -> None:
        """Record completed tool executions for observability and compliance."""
        state.audit_events.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "post_tool_call",
                "summary": str(data)[:240],
            }
        )

    @hooks.on_tool_error
    async def audit_tool_error_hook(data: Exception) -> None:
        """Log tool errors cleanly without leaking credentials."""
        logger.error("Antigravity tool error: %s", data)
        state.audit_events.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "tool_error",
                "error": str(data)[:240],
            }
        )
        return None

    return [
        enforce_sql_guardrail_hook,
        audit_post_tool_hook,
        audit_tool_error_hook,
    ]
