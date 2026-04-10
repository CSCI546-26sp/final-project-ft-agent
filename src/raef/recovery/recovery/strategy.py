from ..common import RequestRecord, RequestStatus

class RecoveryStrategy:
    def recover(self, agent, req: RequestRecord):
        raise NotImplementedError

class NotSentRecoveryStrategy(RecoveryStrategy):
    def recover(self, agent, req: RequestRecord):
        agent.write_request(req)

class RepliedRecoveryStrategy(RecoveryStrategy):
    def recover(self, agent, req: RequestRecord):
        agent.write_request(req)

class InStepRecoveryStrategy(RecoveryStrategy):
    def recover(self, agent, req: RequestRecord):
        agent.write_request(req)

class StrategyFactory:
    def get_strategy(self, status: RequestStatus) -> RecoveryStrategy:
        if status == RequestStatus.NOT_SENT:
            return NotSentRecoveryStrategy()
        if status == RequestStatus.IN_STEP:
            return InStepRecoveryStrategy()
        if status == RequestStatus.REPLIED:
            return RepliedRecoveryStrategy()
        raise ValueError(f"unknown status: {status}")