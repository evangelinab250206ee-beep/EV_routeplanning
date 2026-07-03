"""Continuous trip monitoring helpers for FAST-SAR."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from core.agent_state import DriverRequest, FastSARResult
from core.fast_sar_algorithm import FastSARAlgorithm


@dataclass
class TripMonitor:
    fast_sar: FastSARAlgorithm = field(default_factory=FastSARAlgorithm)
    interval_seconds: int = 120
    history: list[FastSARResult] = field(default_factory=list)

    def check_once(self, request: DriverRequest) -> FastSARResult:
        result = self.fast_sar.run(request)
        self.history.append(result)
        return result

    def sample_monitoring_events(self, request: DriverRequest, checks: int = 3) -> list[dict]:
        events = []
        for index in range(checks):
            result = self.check_once(request)
            events.append(
                {
                    "check": index + 1,
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "selected_route": result.selected_route.route_name if result.selected_route else "",
                    "notification": result.notification,
                    "execution_time_ms": result.execution_time_ms,
                    "agents_activated": len(result.agents_activated),
                }
            )
        return events
