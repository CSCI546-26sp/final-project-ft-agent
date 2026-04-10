"""Tests for the recovery service module.

Add coverage for restart behavior, replay decisions, and crash recovery flows.
"""

import pytest
from collections import defaultdict

from raef.recovery.monitor.pulse_monitor import PulseMonitor
from raef.recovery.health.local_http_checker import LocalHttpHealthChecker
from raef.recovery.recovery.handler import RecoveryHandler
from raef.recovery.recovery.strategy import StrategyFactory
from raef.recovery.common import MockAgent, MockStore, RequestRecord, RequestStatus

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

@pytest.mark.parametrize(
    "requests, expected",
    [
        (
            [],
            [],
        ),
        (
            [
                make_request("r1", RequestStatus.NOT_SENT),
                make_request("r2", RequestStatus.NOT_SENT),
            ],
            [
                make_request("r1", RequestStatus.NOT_SENT),
                make_request("r2", RequestStatus.NOT_SENT),
            ],
        ),
        (
            [
                make_request("r3", RequestStatus.REPLIED),
                make_request("r4", RequestStatus.REPLIED),
            ],
            [
                make_request("r3", RequestStatus.REPLIED),
                make_request("r4", RequestStatus.REPLIED),
            ],
        ),
        (
            [
                make_request("r5", RequestStatus.IN_STEP),
            ],
            [
                make_request("r5", RequestStatus.IN_STEP),
            ],
        ),
        (
            [
                make_request("r1", RequestStatus.NOT_SENT),
                make_request("r2", RequestStatus.IN_STEP),
                make_request("r3", RequestStatus.REPLIED),
                make_request("r4", RequestStatus.IN_STEP),
            ],
            [
                make_request("r1", RequestStatus.NOT_SENT),
                make_request("r2", RequestStatus.IN_STEP),
                make_request("r3", RequestStatus.REPLIED),
                make_request("r4", RequestStatus.IN_STEP),
            ],
        ),
    ],
)

def test_recovery_handler_routes_requests_by_status(requests, expected):
    store = make_store(requests)
    agent = MockAgent()
    factory = StrategyFactory()
    handler = RecoveryHandler(store, factory, agent)

    handler.handle()

    assert agent.data.get("requests", []) == expected


def test_recovery_handler_with_empty_store_does_nothing():
    store = MockStore()
    store.data["requests"] = []

    agent = MockAgent()
    factory = StrategyFactory()
    handler = RecoveryHandler(store, factory, agent)

    handler.handle()

    assert agent.data.get("requests", []) == []

def test_strategy_factory_returns_expected_strategy_type():
    factory = StrategyFactory()

    assert factory.get_strategy(RequestStatus.NOT_SENT).__class__.__name__ == "NotSentRecoveryStrategy"
    assert factory.get_strategy(RequestStatus.IN_STEP).__class__.__name__ == "InStepRecoveryStrategy"
    assert factory.get_strategy(RequestStatus.REPLIED).__class__.__name__ == "RepliedRecoveryStrategy"


def test_unknown_status_raises_error():
    factory = StrategyFactory()

    class FakeStatus:
        pass

    with pytest.raises(ValueError):
        factory.get_strategy(FakeStatus())