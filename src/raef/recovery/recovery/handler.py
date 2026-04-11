from __future__ import annotations

from typing import Any


class RecoveryHandler:
    def __init__(self, store=None, strategy_factory=None, agent=None, *, coordinator=None, run_id: str | None = None):
        self.store = store
        self.strategy_factory = strategy_factory
        self.agent = agent
        self.coordinator = coordinator
        self.run_id = run_id

    def handle(self) -> Any:
        if self.coordinator is not None:
            if not self.run_id:
                raise ValueError("run_id is required when using a recovery coordinator")
            return self.coordinator.recover_run(self.run_id)

        if self.store is None or self.strategy_factory is None or self.agent is None:
            raise ValueError("legacy recovery mode requires store, strategy_factory, and agent")

        request_list = self.store.load_requests()

        for req in request_list:
            strategy = self.strategy_factory.get_strategy(req.status)
            strategy.recover(self.agent, req)
        return None
