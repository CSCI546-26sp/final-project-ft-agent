"""Recovery service module for RAEF.

Define restart-time recovery logic that inspects pending operations, probes
external state, and decides whether to replay or finalize a request.
"""

from enum import Enum

class RequestStatus(Enum):
    NOT_SENT = "not_sent"
    IN_STEP = "in_step"
    REPLIED = "replied"

class RequestRecord:
    def __init__(self, request_id: str, status: RequestStatus, payload: dict):
        self.request_id = request_id
        self.status = status # [NOT_SENT, IN_STEP, REPLIED]
        self.payload = payload

class MockStore:
    def __init__(self):
        self.data = {}
    def load_requests(self):
        return self.data.get("requests", [])