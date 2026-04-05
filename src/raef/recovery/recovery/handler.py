class RecoveryHandler:
    def __init__(self, store, strategy_factory, agent):
        self.store = store
        self.strategy_factory = strategy_factory
        self.agent = agent

    def handle(self):
        request_list = self.store.load_requests()

        for req in request_list:
            strategy = self.strategy_factory.get_strategy(req.status)
            strategy.recover(self.agent, req)