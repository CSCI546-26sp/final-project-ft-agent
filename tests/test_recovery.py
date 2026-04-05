"""Tests for the recovery service module.

Add coverage for restart behavior, replay decisions, and crash recovery flows.
"""

import pytest
from collections import defaultdict

from raef.recovery.monitor.pulse_monitor import PulseMonitor
from raef.recovery.health.local_http_checker import LocalHttpHealthChecker
from raef.recovery.recovery.handler import RecoveryHandler
from raef.recovery.recovery.strategy import StrategyFactory
from raef.recovery.common import MockStore, RequestRecord, RequestStatus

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
            {"not_sent": [], "in_step": [], "replied": []},
        ),
        (
            [
                make_request("r1", RequestStatus.NOT_SENT),
                make_request("r2", RequestStatus.NOT_SENT),
            ],
            {"not_sent": ["r1", "r2"], "in_step": [], "replied": []},
        ),
        (
            [
                make_request("r3", RequestStatus.REPLIED),
                make_request("r4", RequestStatus.REPLIED),
            ],
            {"not_sent": [], "in_step": [], "replied": ["r3", "r4"]},
        ),
        (
            [
                make_request("r5", RequestStatus.IN_STEP),
            ],
            {"not_sent": [], "in_step": ["r5"], "replied": []},
        ),
        (
            [
                make_request("r1", RequestStatus.NOT_SENT),
                make_request("r2", RequestStatus.IN_STEP),
                make_request("r3", RequestStatus.REPLIED),
                make_request("r4", RequestStatus.IN_STEP),
            ],
            {"not_sent": ["r1"], "in_step": ["r2", "r4"], "replied": ["r3"]},
        ),
    ],
)
def test_recovery_handler_routes_requests_by_status(requests, expected):
    store = make_store(requests)
    calls = defaultdict(list)
    factory = StrategyFactory(calls)
    handler = RecoveryHandler(store, factory)

    handler.handle()

    assert dict(calls) == expected


def test_recovery_handler_with_empty_store_does_nothing():
    store = MockStore()
    store.data["requests"] = []

    calls = defaultdict(list)
    factory = StrategyFactory(calls)
    handler = RecoveryHandler(store, factory)

    handler.handle()

    assert dict(calls) == {}


def test_strategy_factory_returns_expected_strategy_type():
    calls = defaultdict(list)
    factory = StrategyFactory(calls)

    assert factory.get_strategy(RequestStatus.NOT_SENT).name == "not_sent"
    assert factory.get_strategy(RequestStatus.IN_STEP).name == "in_step"
    assert factory.get_strategy(RequestStatus.REPLIED).name == "replied"


def test_unknown_status_raises_error():
    calls = defaultdict(list)
    factory = StrategyFactory(calls)

    class FakeStatus:
        pass

    with pytest.raises(ValueError):
        factory.get_strategy(FakeStatus())