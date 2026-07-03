"""Conversation agent for driver-friendly explanations."""

from __future__ import annotations

from agents.base_agent import AgentProfile, BaseEVAgent


class ConversationAgent(BaseEVAgent):
    profile = AgentProfile(
        role="Conversation Agent",
        goal="Translate technical route decisions into simple driver language.",
        backstory="A calm EV travel assistant that explains decisions clearly.",
    )

    def explain(self, technical_summary: str) -> str:
        return technical_summary.strip() or "I checked the trip conditions and everything looks stable."
