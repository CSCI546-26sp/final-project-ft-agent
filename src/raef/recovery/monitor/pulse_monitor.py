class PulseMonitor:
    def __init__(self, health_checker, recovery_handler):
        self.health_checker = health_checker
        self.recovery_handler = recovery_handler

    def run(self):
        while True:
            alive = self.health_checker.is_alive()
            if not alive:
                self.recovery_handler.handle()