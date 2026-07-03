"""Memory agent for current trip context and notification deduplication."""

from __future__ import annotations

from agents.base_agent import AgentProfile, BaseEVAgent


class MemoryAgent(BaseEVAgent):
    profile = AgentProfile(
        role="Memory Agent",
        goal="Remember trip context, cached facts, preferences, and prior alerts.",
        backstory="A compact trip memory that prevents repetitive notifications.",
    )

    def __init__(self) -> None:
        self.context: dict = {"alerts": set(), "cache": {}, "preferences": {}}

    def update(self, **kwargs) -> None:
        self.context.update(kwargs)

    def remember_alert(self, alert_key: str) -> bool:
        alerts: set = self.context.setdefault("alerts", set())
        if alert_key in alerts:
            return False
        alerts.add(alert_key)
        return True
