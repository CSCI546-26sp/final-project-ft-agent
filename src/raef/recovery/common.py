"""Recovery service module for RAEF.

Define restart-time recovery logic that inspects pending operations, probes
external state, and decides whether to replay or finalize a request.
"""

from enum import Enum
from dataclasses import dataclass

class RequestStatus(Enum):
    NOT_SENT = "not_sent"
    IN_STEP = "in_step"
    REPLIED = "replied"

@dataclass
class RequestRecord:
    def __init__(self, request_id: str, status: RequestStatus, payload: dict):
        self.request_id = request_id
        self.status = status
        self.payload = payload

class MockStore:
    def __init__(self):
        self.data = {}
    def load_requests(self):
        return self.data.get("requests", [])
    
class MockAgent:
    def __init__(self):
        self.data = {}
    def write_request(self, req: RequestRecord):
        self.data["requests"] = self.data.get("requests", []) + [req]
    def load_requests(self):
        return self.data.get("requests", [])