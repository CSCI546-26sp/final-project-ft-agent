"""Tests for runtime-backed deterministic recovery and legacy compatibility."""

from __future__ import annotations

from pathlib import Path

import pytest

from raef.logging_service import LoggingService
from raef.models import ExecutionStatus
from raef.recovery.common import MockAgent, MockStore, RequestRecord, RequestStatus
from raef.recovery.coordinator import DeterministicRecoveryCoordinator
from raef.recovery.recovery.handler import RecoveryHandler
from raef.recovery.recovery.strategy import StrategyFactory
from raef.tools.mock_target import IdempotencyMode, JsonKVStore, MockTargetService
from raef.txn_manager import AmbiguousToolError, ToolAdapterProtocol, TransactionDisposition, TransactionManager
from raef.verifier import MockTargetVerifier


def make_store(requests):
    store = MockStore()
    store.data["requests"] = requests
    return store


def make_request(request_id, status, payload=None):
    return RequestRecord(
        request_id=request_id,
        status=status,
        payload=payload or {"k": request_id},
    )


class CommitThenAmbiguousAdapter(ToolAdapterProtocol):
    def __init__(self, target: MockTargetService) -> None:
        self.target = target

    def invoke(
        self,
        *,
        tool_name: str,
        request_payload: dict[str, object],
        execution_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, object]:
        del timeout_s, tool_name
        result = self.target.apply_action(
            action_name=str(request_payload["action_name"]),
            payload=dict(request_payload["payload"]),
            execution_id=execution_id,
        )
        raise AmbiguousToolError("remote commit may have succeeded before ack")
        return result


class MissingThenAmbiguousAdapter(ToolAdapterProtocol):
    def invoke(
        self,
        *,
        tool_name: str,
        request_payload: dict[str, object],
        execution_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, object]:
        del tool_name, request_payload, execution_id, timeout_s
        raise AmbiguousToolError("request may have committed remotely")


def _start_run(service: LoggingService, run_id: str) -> None:
    service.start_run(
        run_id=run_id,
        initial_messages=[{"role": "user", "content": "book flight"}],
        plan_source_text="1. write",
        plan_items=[{"title": "write"}],
    )


def _make_target(tmp_path: Path) -> MockTargetService:
    return MockTargetService(
        JsonKVStore(tmp_path / "target.json"),
        idempotency_mode=IdempotencyMode.IDEMPOTENT,
    )


def test_recovery_handler_routes_requests_by_status_in_legacy_mode():
    store = make_store(
        [
            make_request("r1", RequestStatus.NOT_SENT),
            make_request("r2", RequestStatus.IN_STEP),
            make_request("r3", RequestStatus.REPLIED),
        ]
    )
    agent = MockAgent()
    handler = RecoveryHandler(store, StrategyFactory(), agent)

    handler.handle()

    assert agent.data.get("requests", []) == store.load_requests()


def test_recovery_handler_uses_runtime_coordinator_when_provided(tmp_path: Path) -> None:
    service = LoggingService.with_data_root(tmp_path / "runtime", soft_write_enabled=False)
    run_id = "run-handler-1"
    _start_run(service, run_id)
    service.record_tool_intent(
        run_id=run_id,
        plan_item_id="step_0",
        execution_id="exec-handler-1",
        tool_name="apply-action",
        operation_type="WRITE",
        request_payload={"action_name": "set_value", "payload": {"key": "k", "value": 1}},
    )
    service.record_tool_dispatch(run_id, "exec-handler-1")
    service.record_tool_result(
        run_id=run_id,
        execution_id="exec-handler-1",
        result_status="timeout",
        response_payload=None,
        execution_status=ExecutionStatus.UNCERTAIN.value,
    )

    coordinator = DeterministicRecoveryCoordinator(
        service,
        verifier=MockTargetVerifier(_make_target(tmp_path)),
    )
    result = RecoveryHandler(coordinator=coordinator, run_id=run_id).handle()

    assert result.run_id == run_id
    assert result.outcomes[0].final_status == ExecutionStatus.VERIFIED_NOT_FOUND


def test_recovery_builds_cases_from_runtime_execution_records(tmp_path: Path) -> None:
    service = LoggingService.with_data_root(tmp_path / "runtime", soft_write_enabled=False)
    run_id = "run-cases-1"
    _start_run(service, run_id)
    service.record_tool_intent(
        run_id=run_id,
        plan_item_id="step_0",
        execution_id="exec-case-1",
        tool_name="apply-action",
        operation_type="WRITE",
        request_payload={"action_name": "set_value", "payload": {"key": "k", "value": 1}},
    )
    service.record_tool_dispatch(run_id, "exec-case-1")
    service.record_tool_result(
        run_id=run_id,
        execution_id="exec-case-1",
        result_status="timeout",
        response_payload=None,
        execution_status=ExecutionStatus.UNCERTAIN.value,
    )
    service.record_tool_intent(
        run_id=run_id,
        plan_item_id="step_0",
        execution_id="exec-case-2",
        tool_name="query-state",
        operation_type="READ",
        request_payload={"query_name": "get_value", "payload": {"key": "k"}},
    )

    result = DeterministicRecoveryCoordinator(
        service,
        verifier=MockTargetVerifier(_make_target(tmp_path)),
    ).recover_run(run_id)

    assert {case.execution_id for case in result.cases} == {"exec-case-1", "exec-case-2"}
    assert {outcome.execution_id for outcome in result.outcomes} == {"exec-case-1", "exec-case-2"}


def test_uncertain_write_recovers_to_verified_committed(tmp_path: Path) -> None:
    service = LoggingService.with_data_root(tmp_path / "runtime", soft_write_enabled=False)
    run_id = "run-committed-1"
    _start_run(service, run_id)
    target = _make_target(tmp_path)
    manager = TransactionManager(service)

    txn_result = manager.execute_tool(
        run_id=run_id,
        plan_item_id="step_0",
        tool_name="apply-action",
        request_payload={"action_name": "set_value", "payload": {"key": "orders/1", "value": {"status": "ordered"}}},
        operation_type="WRITE",
        adapter=CommitThenAmbiguousAdapter(target),
        idempotency_supported=True,
    )

    assert txn_result.disposition == TransactionDisposition.PENDING_RECOVERY
    recovery_result = DeterministicRecoveryCoordinator(
        service,
        verifier=MockTargetVerifier(target),
    ).recover_run(run_id)

    record = service.get_external_result(txn_result.execution_id)
    assert record is not None
    assert record.execution_status == ExecutionStatus.VERIFIED_COMMITTED
    assert recovery_result.unresolved_execution_ids == []


def test_uncertain_write_recovers_to_verified_not_found(tmp_path: Path) -> None:
    service = LoggingService.with_data_root(tmp_path / "runtime", soft_write_enabled=False)
    run_id = "run-missing-1"
    _start_run(service, run_id)
    target = _make_target(tmp_path)
    manager = TransactionManager(service)

    txn_result = manager.execute_tool(
        run_id=run_id,
        plan_item_id="step_0",
        tool_name="apply-action",
        request_payload={"action_name": "set_value", "payload": {"key": "orders/2", "value": {"status": "ordered"}}},
        operation_type="WRITE",
        adapter=MissingThenAmbiguousAdapter(),
        idempotency_supported=True,
    )

    assert txn_result.disposition == TransactionDisposition.PENDING_RECOVERY
    recovery_result = DeterministicRecoveryCoordinator(
        service,
        verifier=MockTargetVerifier(target),
    ).recover_run(run_id)

    record = service.get_external_result(txn_result.execution_id)
    assert record is not None
    assert record.execution_status == ExecutionStatus.VERIFIED_NOT_FOUND
    assert recovery_result.outcomes[0].action == "mark_verified_not_found"


def test_uncertain_write_can_replay_when_tool_is_marked_replay_safe(tmp_path: Path) -> None:
    service = LoggingService.with_data_root(tmp_path / "runtime", soft_write_enabled=False)
    run_id = "run-replay-1"
    _start_run(service, run_id)
    target = _make_target(tmp_path)
    manager = TransactionManager(service)

    txn_result = manager.execute_tool(
        run_id=run_id,
        plan_item_id="step_0",
        tool_name="apply-action",
        request_payload={"action_name": "set_value", "payload": {"key": "orders/3", "value": {"status": "ordered"}}},
        operation_type="WRITE",
        adapter=MissingThenAmbiguousAdapter(),
        idempotency_supported=True,
    )

    def replay(case):
        payload = case.request_payload or {}
        return target.apply_action(
            action_name=str(payload["action_name"]),
            payload=dict(payload["payload"]),
            execution_id=case.execution_id,
        )

    recovery_result = DeterministicRecoveryCoordinator(
        service,
        verifier=MockTargetVerifier(target),
        replay_executor=replay,
        replay_safe_tools={"apply-action"},
    ).recover_run(run_id)

    record = service.get_external_result(txn_result.execution_id)
    assert record is not None
    assert record.execution_status == ExecutionStatus.ACKED
    assert recovery_result.outcomes[0].action == "replay_execution"


def test_runtime_recovery_emits_recovery_events(tmp_path: Path) -> None:
    service = LoggingService.with_data_root(tmp_path / "runtime", soft_write_enabled=False)
    run_id = "run-events-1"
    _start_run(service, run_id)
    target = _make_target(tmp_path)
    manager = TransactionManager(service)
    txn_result = manager.execute_tool(
        run_id=run_id,
        plan_item_id="step_0",
        tool_name="apply-action",
        request_payload={"action_name": "set_value", "payload": {"key": "orders/4", "value": {"status": "ordered"}}},
        operation_type="WRITE",
        adapter=CommitThenAmbiguousAdapter(target),
        idempotency_supported=True,
    )

    DeterministicRecoveryCoordinator(service, verifier=MockTargetVerifier(target)).recover_run(run_id)

    event_types = [event.event_type for event in service.read_run_events(run_id)]
    assert txn_result.disposition == TransactionDisposition.PENDING_RECOVERY
    assert "RECOVERY_STARTED" in event_types
    assert "RECOVERY_ACTION_RECORDED" in event_types
