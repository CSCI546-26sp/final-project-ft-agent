from common import RequestRecord, RequestStatus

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
    def __init__(self, calls):
        self.calls = calls
    def get_strategy(self, status: RequestStatus) -> RecoveryStrategy:
        if status == RequestStatus.NOT_SENT:
            return NotSentRecoveryStrategy()
        if status == RequestStatus.IN_STEP:
            return InStepRecoveryStrategy()
        if status == RequestStatus.REPLIED:
            return RepliedRecoveryStrategy()
        raise ValueError(f"unknown status: {status}")