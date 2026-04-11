"""Transaction manager module for RAEF.

Intercept tool calls, assign execution identifiers, guard against duplicate
requests, and coordinate log-before-send behavior.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from typing import Any, Protocol

from .agent_state import ExternalResultRecord, ExternalResultStatus
from .logging_service import LoggingService
from .models import ExecutionStatus, OperationType


class AmbiguousToolError(RuntimeError):
    """Raised when a dispatched tool call may already have executed remotely."""


class TransactionDisposition(str, Enum):
    """High-level outcome for one logical tool invocation."""

    SUCCEEDED = "succeeded"
    REUSED = "reused"
    PENDING_RECOVERY = "pending_recovery"
    FAILED = "failed"


@dataclass(slots=True)
class TransactionResult:
    """Return value from the transaction manager."""

    execution_id: str
    disposition: TransactionDisposition
    record: ExternalResultRecord
    exception: Exception | None = None

    @property
    def response_payload(self) -> dict[str, Any] | None:
        return self.record.response_payload

    @property
    def execution_status(self) -> ExecutionStatus:
        return self.record.execution_status

    @property
    def result_status(self) -> ExternalResultStatus:
        return self.record.result_status


class ToolAdapterProtocol(Protocol):
    """Adapter contract for invoking a tool under transaction control."""

    def invoke(
        self,
        *,
        tool_name: str,
        request_payload: dict[str, Any],
        execution_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Execute the tool call and return a dictionary payload."""


class FunctionToolAdapter:
    """Adapter that wraps a simple ``tool_fn(arguments) -> dict`` callable."""

    def __init__(self, tool_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self.tool_fn = tool_fn

    def invoke(
        self,
        *,
        tool_name: str,
        request_payload: dict[str, Any],
        execution_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        del tool_name, execution_id, timeout_s
        return self.tool_fn(request_payload)


def build_execution_id(
    *,
    run_id: str,
    plan_item_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    invocation_key: str | None = None,
) -> str:
    """Build deterministic execution id for replay-safe tool identity."""

    if not isinstance(arguments, dict):
        raise ValueError("arguments must be a dictionary")
    canonical_args = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    raw_parts = [run_id, plan_item_id, tool_name]
    if invocation_key is not None:
        raw_parts.append(invocation_key)
    raw_parts.append(canonical_args)
    raw = "|".join(raw_parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"exec_{digest}"


class TransactionManager:
    """Live-path coordinator for one logical tool invocation."""

    _REUSABLE_SUCCESS_STATUSES = {
        ExecutionStatus.ACKED,
        ExecutionStatus.VERIFIED_COMMITTED,
    }
    _PENDING_RECOVERY_STATUSES = {
        ExecutionStatus.INTENT_LOGGED,
        ExecutionStatus.DISPATCHED,
        ExecutionStatus.UNCERTAIN,
        ExecutionStatus.VERIFIED_NOT_FOUND,
        ExecutionStatus.REPLAYED,
    }

    def __init__(self, logging_service: LoggingService, *, dispatch_reads: bool = False) -> None:
        self.logging_service = logging_service
        self.dispatch_reads = dispatch_reads # if the read only calls also assign a DISPATCHED state

    def execute_tool(
        self,
        *,
        run_id: str,
        plan_item_id: str,
        tool_name: str,
        request_payload: dict[str, Any],
        operation_type: OperationType | str,
        adapter: ToolAdapterProtocol,
        invocation_key: str | None = None,
        timeout_s: float | None = None,
        idempotency_supported: bool = False,
    ) -> TransactionResult:
        """Execute one tool call with durable log-before-send behavior."""

        normalized_operation = _normalize_operation_type(operation_type)
        execution_id = build_execution_id(
            run_id=run_id,
            plan_item_id=plan_item_id,
            tool_name=tool_name,
            arguments=request_payload,
            invocation_key=invocation_key,
        )

        existing = self.logging_service.get_external_result(execution_id)
        if existing is not None:
            return self._handle_existing(existing)

        self.logging_service.record_tool_intent(
            run_id=run_id,
            plan_item_id=plan_item_id,
            execution_id=execution_id,
            tool_name=tool_name,
            operation_type=normalized_operation.value,
            request_payload=request_payload,
        )

        current = self.logging_service.get_external_result(execution_id)
        if current is None:
            raise RuntimeError(f"tool intent missing after logging for execution_id={execution_id}")
        if current.execution_status != ExecutionStatus.INTENT_LOGGED:
            return self._handle_existing(current)

        if normalized_operation == OperationType.WRITE or self.dispatch_reads:
            self.logging_service.record_tool_dispatch(run_id=run_id, execution_id=execution_id)

        try:
            response_payload = adapter.invoke(
                tool_name=tool_name,
                request_payload=request_payload,
                execution_id=execution_id if normalized_operation == OperationType.WRITE and idempotency_supported else None,
                timeout_s=timeout_s,
            )
            if not isinstance(response_payload, dict):
                raise ValueError("tool output must be a dictionary")
        except AmbiguousToolError as exc:
            if normalized_operation == OperationType.WRITE:
                record = self.logging_service.record_tool_result(
                    run_id=run_id,
                    execution_id=execution_id,
                    result_status=ExternalResultStatus.TIMEOUT.value,
                    response_payload=None,
                    error_message=str(exc),
                    tool_name=tool_name,
                    operation_type=normalized_operation.value,
                    request_payload=request_payload,
                    plan_item_id=plan_item_id,
                    execution_status=ExecutionStatus.UNCERTAIN.value,
                )
                return TransactionResult(
                    execution_id=execution_id,
                    disposition=TransactionDisposition.PENDING_RECOVERY,
                    record=record,
                    exception=exc,
                )

            record = self.logging_service.record_tool_result(
                run_id=run_id,
                execution_id=execution_id,
                result_status=ExternalResultStatus.ERROR.value,
                response_payload=None,
                error_message=str(exc),
                tool_name=tool_name,
                operation_type=normalized_operation.value,
                request_payload=request_payload,
                plan_item_id=plan_item_id,
                execution_status=ExecutionStatus.FAILED.value,
            )
            return TransactionResult(
                execution_id=execution_id,
                disposition=TransactionDisposition.FAILED,
                record=record,
                exception=exc,
            )
        except Exception as exc:
            record = self.logging_service.record_tool_result(
                run_id=run_id,
                execution_id=execution_id,
                result_status=ExternalResultStatus.ERROR.value,
                response_payload=None,
                error_message=str(exc),
                tool_name=tool_name,
                operation_type=normalized_operation.value,
                request_payload=request_payload,
                plan_item_id=plan_item_id,
                execution_status=ExecutionStatus.FAILED.value,
            )
            return TransactionResult(
                execution_id=execution_id,
                disposition=TransactionDisposition.FAILED,
                record=record,
                exception=exc,
            )

        record = self.logging_service.record_tool_result(
            run_id=run_id,
            execution_id=execution_id,
            result_status=ExternalResultStatus.OK.value,
            response_payload=response_payload,
            tool_name=tool_name,
            operation_type=normalized_operation.value,
            request_payload=request_payload,
            plan_item_id=plan_item_id,
            execution_status=ExecutionStatus.ACKED.value,
        )
        return TransactionResult(
            execution_id=execution_id,
            disposition=TransactionDisposition.SUCCEEDED,
            record=record,
        )

    def execute_callable(
        self,
        *,
        run_id: str,
        plan_item_id: str,
        tool_name: str,
        request_payload: dict[str, Any],
        operation_type: OperationType | str,
        tool_fn: Callable[[dict[str, Any]], dict[str, Any]],
        invocation_key: str | None = None,
        timeout_s: float | None = None,
        idempotency_supported: bool = False,
    ) -> TransactionResult:
        """Convenience wrapper for simple callable-based tools."""

        return self.execute_tool(
            run_id=run_id,
            plan_item_id=plan_item_id,
            tool_name=tool_name,
            request_payload=request_payload,
            operation_type=operation_type,
            adapter=FunctionToolAdapter(tool_fn),
            invocation_key=invocation_key,
            timeout_s=timeout_s,
            idempotency_supported=idempotency_supported,
        )

    def _handle_existing(self, record: ExternalResultRecord) -> TransactionResult:
        if record.execution_status in self._REUSABLE_SUCCESS_STATUSES:
            return TransactionResult(
                execution_id=record.execution_id,
                disposition=TransactionDisposition.REUSED,
                record=record,
            )
        if record.execution_status == ExecutionStatus.FAILED:
            return TransactionResult(
                execution_id=record.execution_id,
                disposition=TransactionDisposition.FAILED,
                record=record,
            )
        if record.execution_status in self._PENDING_RECOVERY_STATUSES:
            return TransactionResult(
                execution_id=record.execution_id,
                disposition=TransactionDisposition.PENDING_RECOVERY,
                record=record,
            )
        raise ValueError(f"unsupported execution status: {record.execution_status.value}")


def _normalize_operation_type(raw: OperationType | str) -> OperationType:
    if isinstance(raw, OperationType):
        return raw
    return OperationType(raw.strip().upper())
