"""LangChain-oriented adapter helpers for RAEF logging.

This module focuses on logging-relevant behavior:
- tool metadata gates (read-only/concurrency-safe/permission checks),
- replay-safe identity helpers for tool executions/messages.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Callable

from ..logging_service import LoggingService
from ..models import ExecutionStatus


class ToolPermissionError(RuntimeError):
    """Raised when a tool permission gate denies a call."""


@dataclass(frozen=True)
class ToolPolicy:
    """Metadata gates used by middleware policy and logging."""

    is_read_only: bool
    is_concurrency_safe: bool = False
    requires_permission: bool = False
    permission_label: str | None = None


def build_execution_id(
    *,
    run_id: str,
    plan_item_id: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> str:
    """Build deterministic execution id for replay-safe tool identity."""

    canonical_args = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
    raw = f"{run_id}|{plan_item_id}|{tool_name}|{canonical_args}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"exec_{digest}"


def build_message_id(
    *,
    run_id: str,
    role: str,
    content: str,
    index_hint: int,
) -> str:
    """Build deterministic message id for replay-safe transcript identity."""

    raw = f"{run_id}|{role}|{index_hint}|{content}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
    return f"msg_{digest}"


def wrap_langchain_tool(
    *,
    run_id: str,
    plan_item_id: str,
    tool_name: str,
    tool_fn: Callable[[dict[str, Any]], dict[str, Any]],
    logging_service: LoggingService,
    policy: ToolPolicy,
    permission_check: Callable[[dict[str, Any]], bool] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Wrap one tool function with RAEF logging + policy gates.

    Returned callable is framework-agnostic, but can be used directly as the
    body for a LangChain tool.
    """

    operation_type = "READ" if policy.is_read_only else "WRITE"

    def wrapped(arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be a dictionary")

        if policy.requires_permission:
            granted = False
            if permission_check is not None:
                granted = bool(permission_check(arguments))
            if not granted:
                label = policy.permission_label or tool_name
                raise ToolPermissionError(f"permission denied for tool: {label}")

        execution_id = build_execution_id(
            run_id=run_id,
            plan_item_id=plan_item_id,
            tool_name=tool_name,
            arguments=arguments,
        )

        logging_service.record_tool_intent(
            run_id=run_id,
            plan_item_id=plan_item_id,
            execution_id=execution_id,
            tool_name=tool_name,
            operation_type=operation_type,
            request_payload=arguments,
        )

        if not policy.is_read_only:
            logging_service.record_tool_dispatch(run_id=run_id, execution_id=execution_id)

        try:
            output = tool_fn(arguments)
            if not isinstance(output, dict):
                raise ValueError("tool output must be a dictionary")

            logging_service.record_tool_result(
                run_id=run_id,
                execution_id=execution_id,
                result_status="ok",
                response_payload=output,
                tool_name=tool_name,
                operation_type=operation_type,
                request_payload=arguments,
                plan_item_id=plan_item_id,
                execution_status=ExecutionStatus.ACKED.value,
            )
            return output
        except Exception as exc:
            status = (
                ExecutionStatus.UNCERTAIN.value
                if not policy.is_read_only
                else ExecutionStatus.FAILED.value
            )
            logging_service.record_tool_result(
                run_id=run_id,
                execution_id=execution_id,
                result_status="timeout" if not policy.is_read_only else "error",
                response_payload=None,
                error_message=str(exc),
                tool_name=tool_name,
                operation_type=operation_type,
                request_payload=arguments,
                plan_item_id=plan_item_id,
                execution_status=status,
                clear_pending=not policy.is_read_only,
            )
            raise

    return wrapped
