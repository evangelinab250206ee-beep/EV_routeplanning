"""Evaluation metrics for comparing all-agent execution with FAST-SAR."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter


@dataclass
class MetricsCollector:
    agent_times_ms: dict[str, float] = field(default_factory=dict)
    agents_activated: list[str] = field(default_factory=list)
    replan_events: int = 0
    traditional_all_agent_time_ms: float = 0.0
    fast_sar_time_ms: float = 0.0

    def time_agent(self, name: str):
        start = perf_counter()

        class Timer:
            def __enter__(inner_self):
                return inner_self

            def __exit__(inner_self, exc_type, exc, tb):
                elapsed = (perf_counter() - start) * 1000
                self.agent_times_ms[name] = elapsed
                if name not in self.agents_activated:
                    self.agents_activated.append(name)

        return Timer()

    def export(self, route_scores: list[dict] | None = None, cache_stats: dict | None = None) -> dict:
        return {
            "agent_execution_time_ms": self.agent_times_ms,
            "agents_activated": self.agents_activated,
            "number_of_agents_activated": len(self.agents_activated),
            "traditional_all_agent_execution_time_ms": self.traditional_all_agent_time_ms,
            "fast_sar_execution_time_ms": self.fast_sar_time_ms,
            "estimated_speedup_pct": self._speedup(),
            "replanning_events": self.replan_events,
            "route_scores": route_scores or [],
            "cache": cache_stats or {},
        }

    def _speedup(self) -> float:
        if self.traditional_all_agent_time_ms <= 0:
            return 0.0
        saved = self.traditional_all_agent_time_ms - self.fast_sar_time_ms
        return max(0.0, saved / self.traditional_all_agent_time_ms * 100)
