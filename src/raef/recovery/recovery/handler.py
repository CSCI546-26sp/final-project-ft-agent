from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ...agent_state import ExternalResultRecord
from ...logging_service import LoggingService
from ..common import DEFAULT_WAIT_SECONDS, RecoveryAction, RecoveryDecision, RequestRecord
from .strategy import StrategyFactory


class RecoveryCoordinator:
    """Runtime recovery coordinator backed by LoggingService."""

    def __init__(
        self,
        logging_service: LoggingService,
        *,
        strategy_factory: StrategyFactory | None = None,
        default_wait_seconds: float = DEFAULT_WAIT_SECONDS,
        on_handoff: Callable[[RecoveryDecision], None] | None = None,
    ) -> None:
        self.logging_service = logging_service
        self.strategy_factory = strategy_factory or StrategyFactory(
            default_wait_seconds=default_wait_seconds
        )
        self.on_handoff = on_handoff
        self._handoff_emitted: set[str] = set()

    def recover_run(
        self,
        run_id: str,
        *,
        now: datetime | None = None,
    ) -> list[RecoveryDecision]:
        runtime_strategy = self.strategy_factory.build_runtime()
        now = now or datetime.now(UTC)

        context = self.logging_service.context_service.load_context(run_id)
        if context is None:
            return []

        records = {
            record.execution_id: record
            for record in self.logging_service.list_external_results(run_id)
        }
        pending_ids = set(self.logging_service.list_pending_executions(run_id))
        candidate_ids = sorted(set(records.keys()) | pending_ids)

        decisions: list[RecoveryDecision] = []
        for execution_id in candidate_ids:
            record = records.get(execution_id)
            if record is None:
                decision = RecoveryDecision(
                    run_id=run_id,
                    execution_id=execution_id,
                    action=RecoveryAction.HANDOFF_RETRY_OR_ABANDON,
                    reason="pending execution is missing durable external result",
                    execution_status=None,
                )
                self._emit_handoff_if_needed(decision)
                decisions.append(decision)
                continue

            decision = runtime_strategy.decide(
                run_id=run_id,
                execution_id=execution_id,
                record=record,
                now=now,
            )

            if decision.action == RecoveryAction.MARK_COMMITTED:
                self._reconcile_tool_message(run_id=run_id, record=record)
            elif decision.action == RecoveryAction.HANDOFF_RETRY_OR_ABANDON:
                self._emit_handoff_if_needed(decision)

            decisions.append(decision)

        return decisions

    def _emit_handoff_if_needed(self, decision: RecoveryDecision) -> None:
        if self.on_handoff is None:
            return
        key = (
            f"{decision.run_id}:{decision.execution_id}:{decision.action.value}:"
            f"{decision.execution_status.value if decision.execution_status else 'none'}:"
            f"{decision.wait_until.isoformat() if decision.wait_until else 'none'}"
        )
        if key in self._handoff_emitted:
            return
        self._handoff_emitted.add(key)
        self.on_handoff(decision)

    def _reconcile_tool_message(self, *, run_id: str, record: ExternalResultRecord) -> None:
        if record.response_payload is None:
            return
        context = self.logging_service.context_service.load_context(run_id)
        if context is None:
            return
        for message in context.messages:
            if message.role == "tool" and message.tool_call_id == record.execution_id:
                return

        content = json.dumps(record.response_payload, sort_keys=True, separators=(",", ":"))
        self.logging_service.record_context_message(
            run_id=run_id,
            role="tool",
            content=content,
            name=record.tool_name,
            tool_call_id=record.execution_id,
            meta={
                "source": "recovery",
                "reconciled": True,
                "execution_status": record.execution_status.value,
            },
        )


class RecoveryHandler:
    """Compatibility wrapper for legacy + runtime recovery call paths."""

    def __init__(
        self,
        store_or_coordinator: Any,
        strategy_factory: Any | None = None,
        agent: Any | None = None,
    ) -> None:
        if isinstance(store_or_coordinator, RecoveryCoordinator):
            self._coordinator = store_or_coordinator
            self.store = None
            self.strategy_factory = None
            self.agent = None
            return

        self._coordinator = None
        self.store = store_or_coordinator
        self.strategy_factory = strategy_factory
        self.agent = agent

    def recover_run(
        self,
        run_id: str,
        *,
        now: datetime | None = None,
    ) -> list[RecoveryDecision]:
        if self._coordinator is None:
            raise RuntimeError("recover_run requires RecoveryCoordinator mode")
        return self._coordinator.recover_run(run_id, now=now)

    def handle(self):
        if self._coordinator is not None:
            raise RuntimeError("runtime RecoveryHandler requires explicit recover_run(run_id)")

        request_list = self.store.load_requests()
        for req in request_list:
            if not isinstance(req, RequestRecord):
                continue
            strategy = self.strategy_factory.get_strategy(req.status)
            strategy.recover(self.agent, req)
