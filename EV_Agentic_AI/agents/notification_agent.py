"""Driver notification agent."""

from __future__ import annotations

from agents.base_agent import AgentProfile, BaseEVAgent
from agents.memory_agent import MemoryAgent


class NotificationAgent(BaseEVAgent):
    profile = AgentProfile(
        role="Notification Agent",
        goal="Interrupt the driver only for meaningful route changes.",
        backstory="A concise driving assistant that avoids noisy repeated alerts.",
    )

    def notify(self, event: str, message: str, memory: MemoryAgent | None = None) -> str:
        if memory and not memory.remember_alert(event):
            return ""
        return message
