from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from ...agent_state import ExternalResultRecord
from ...models import ExecutionStatus
from ..common import (
    DEFAULT_WAIT_SECONDS,
    RecoveryAction,
    RecoveryDecision,
    RequestRecord,
    RequestStatus,
    is_committed_status,
    resolve_wait_deadline,
)


class RecoveryStrategy(Protocol):
    def decide(
        self,
        *,
        run_id: str,
        execution_id: str,
        record: ExternalResultRecord,
        now: datetime,
    ) -> RecoveryDecision:
        """Generate recovery decision for one external result record."""


@dataclass(slots=True)
class RuntimeRecoveryStrategy:
    default_wait_seconds: float = DEFAULT_WAIT_SECONDS

    def decide(
        self,
        *,
        run_id: str,
        execution_id: str,
        record: ExternalResultRecord,
        now: datetime,
    ) -> RecoveryDecision:
        status = record.execution_status

        if status == ExecutionStatus.INTENT_LOGGED:
            return RecoveryDecision(
                run_id=run_id,
                execution_id=execution_id,
                action=RecoveryAction.REPLAY,
                reason="intent recorded but dispatch not observed",
                execution_status=status,
            )

        if status in {ExecutionStatus.DISPATCHED, ExecutionStatus.UNCERTAIN, ExecutionStatus.REPLAYED}:
            wait_seconds, deadline = resolve_wait_deadline(
                started_at=record.updated_at,
                request_payload=record.request_payload,
                fallback_seconds=self.default_wait_seconds,
            )
            if now < deadline:
                return RecoveryDecision(
                    run_id=run_id,
                    execution_id=execution_id,
                    action=RecoveryAction.RESUME_WAITING,
                    reason="in-step execution still inside waiting window",
                    execution_status=status,
                    wait_timeout_seconds=wait_seconds,
                    wait_until=deadline,
                )
            return RecoveryDecision(
                run_id=run_id,
                execution_id=execution_id,
                action=RecoveryAction.HANDOFF_RETRY_OR_ABANDON,
                reason="in-step execution exceeded waiting window",
                execution_status=status,
                wait_timeout_seconds=wait_seconds,
                wait_until=deadline,
            )

        if status == ExecutionStatus.VERIFIED_NOT_FOUND:
            return RecoveryDecision(
                run_id=run_id,
                execution_id=execution_id,
                action=RecoveryAction.REPLAY,
                reason="target verification indicates missing commit",
                execution_status=status,
            )

        if is_committed_status(status):
            return RecoveryDecision(
                run_id=run_id,
                execution_id=execution_id,
                action=RecoveryAction.MARK_COMMITTED,
                reason="execution already committed",
                execution_status=status,
            )

        if status == ExecutionStatus.FAILED:
            return RecoveryDecision(
                run_id=run_id,
                execution_id=execution_id,
                action=RecoveryAction.HANDOFF_RETRY_OR_ABANDON,
                reason="execution previously failed and requires policy handoff",
                execution_status=status,
            )

        return RecoveryDecision(
            run_id=run_id,
            execution_id=execution_id,
            action=RecoveryAction.HANDOFF_RETRY_OR_ABANDON,
            reason=f"unhandled status={status.value}",
            execution_status=status,
        )


# Legacy mock strategies kept for backward compatibility.
class LegacyRecoveryStrategy:
    def recover(self, agent, req: RequestRecord) -> None:
        raise NotImplementedError


class NotSentRecoveryStrategy(LegacyRecoveryStrategy):
    def recover(self, agent, req: RequestRecord) -> None:
        agent.write_request(req)


class RepliedRecoveryStrategy(LegacyRecoveryStrategy):
    def recover(self, agent, req: RequestRecord) -> None:
        agent.write_request(req)


class InStepRecoveryStrategy(LegacyRecoveryStrategy):
    def recover(self, agent, req: RequestRecord) -> None:
        agent.write_request(req)


class StrategyFactory:
    """Factory for both runtime and legacy strategy usage."""

    def __init__(self, *, default_wait_seconds: float = DEFAULT_WAIT_SECONDS) -> None:
        self._runtime = RuntimeRecoveryStrategy(default_wait_seconds=default_wait_seconds)

    def build_runtime(self) -> RuntimeRecoveryStrategy:
        return self._runtime

    def get_strategy(self, status: RequestStatus) -> LegacyRecoveryStrategy:
        if status == RequestStatus.NOT_SENT:
            return NotSentRecoveryStrategy()
        if status == RequestStatus.IN_STEP:
            return InStepRecoveryStrategy()
        if status == RequestStatus.REPLIED:
            return RepliedRecoveryStrategy()
        raise ValueError(f"unknown status: {status}")
