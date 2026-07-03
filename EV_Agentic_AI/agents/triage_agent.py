"""Triage agent for classifying driver requests."""

from __future__ import annotations

from agents.base_agent import AgentProfile, BaseEVAgent


class TriageAgent(BaseEVAgent):
    profile = AgentProfile(
        role="Triage Agent",
        goal="Classify driver intent before running expensive route agents.",
        backstory="A fast front-door classifier for the FAST-SAR workflow.",
    )

    INTENTS = {
        "emergency": ("emergency", "help", "sos", "accident", "breakdown"),
        "route_planning": ("route", "navigate", "destination", "best way", "find best", "go to"),
        "weather_query": ("weather", "rain", "cloud", "wind", "storm"),
        "solar_query": ("solar", "sunlight", "irradiance", "generation"),
        "battery_query": ("battery", "range", "soc", "charge left"),
        "charging_query": ("charging", "charger", "station", "plug"),
        "traffic_query": ("traffic", "congestion", "delay", "jam"),
    }

    def classify(self, message: str) -> str:
        text = message.lower()
        for intent, keywords in self.INTENTS.items():
            if any(keyword in text for keyword in keywords):
                return intent
        return "general_chat"
