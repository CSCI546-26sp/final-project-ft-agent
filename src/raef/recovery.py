"""Recovery service module for RAEF.

Define restart-time recovery logic that inspects pending operations, probes
external state, and decides whether to replay or finalize a request.
"""
import requests

class RequestRecord:
    def __init__(self, request_id: str, status, payload: dict):
        self.request_id = request_id
        self.status = status # [NOT_SENT, IN_STEP, REPLIED]
        self.payload = payload

class PulseMonitor:
    def __init__(self, health_checker, recovery_handler):
        self.health_checker = health_checker
        self.recovery_handler = recovery_handler

    def run(self):
        while True:
            alive = self.health_checker.is_alive()
            if not alive:
                self.recovery_handler.handle()

class HealthChecker:
    def is_alive(self) -> bool:
        raise NotImplementedError

class HttpHealthChecker(HealthChecker):
    def __init__(self, url: str, timeout: int = 2):
        self.url = url
        self.timeout = timeout

    def is_alive(self) -> bool:
        try:
            resp = requests.get(self.url, timeout=self.timeout)
            return resp.status_code == 200
        except Exception:
            return False

class RecoveryHandler:
    def __init__(self, store, strategy_factory):
        self.store = store
        self.strategy_factory = strategy_factory

    def handle(self):
        request_list = self.store.load_requests()

        for req in request_list:
            strategy = self.strategy_factory.get_strategy(req.status)
            strategy.recover(req)

class RecoveryStrategy:
    def recover(self, req: RequestRecord):
        raise NotImplementedError

class NotSentRecoveryStrategy(RecoveryStrategy):
    def recover(self, req: RequestRecord):
        print(f"resend request {req.request_id}")

class RepliedRecoveryStrategy(RecoveryStrategy):
    def recover(self, req: RequestRecord):
        print(f"restore replied result for {req.request_id}")

class InStepRecoveryStrategy(RecoveryStrategy):
    def recover(self, req: RequestRecord):
        print(f"special recover for in-step request {req.request_id}")

class StrategyFactory:
    def get_strategy(self, status) -> RecoveryStrategy:
        if status == "NOT_SENT":
            return NotSentRecoveryStrategy()
        if status == "IN_STEP":
            return InStepRecoveryStrategy()
        if status == "REPLIED":
            return RepliedRecoveryStrategy()
        raise ValueError(f"unknown status: {status}")