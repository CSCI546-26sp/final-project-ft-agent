import requests
from health.base import HealthChecker

class LocalHttpHealthChecker(HealthChecker):
    def __init__(self, port: int, path: str = "/health", timeout: int = 2):
        self.url = f"http://127.0.0.1:{port}{path}"
        self.timeout = timeout

    def is_alive(self) -> bool:
        try:
            resp = requests.get(self.url, timeout=self.timeout)
            return resp.status_code == 200
        except Exception:
            return False