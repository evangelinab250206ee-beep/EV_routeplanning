"""Reflection agent for event-based trip re-evaluation."""

from __future__ import annotations

from agents.base_agent import AgentProfile, BaseEVAgent


class ReflectionAgent(BaseEVAgent):
    profile = AgentProfile(
        role="Reflection Agent",
        goal="Re-plan only when meaningful trip conditions change.",
        backstory="A stability guard that prevents unnecessary route switching.",
    )

    def should_replan(self, previous: dict, current: dict) -> tuple[bool, str]:
        if current.get("rain_impact") == "High" and previous.get("rain_impact") != "High":
            return True, "Rain impact became High."
        if current.get("battery_soc_pct", 100) < 20:
            return True, "Battery fell below 20%."
        if current.get("traffic_delay_min", 0) - previous.get("traffic_delay_min", 0) > 10:
            return True, "Traffic delay increased by more than 10 minutes."
        old_solar = max(float(previous.get("solar_gain_kwh", 0)), 0.1)
        new_solar = float(current.get("solar_gain_kwh", old_solar))
        if new_solar < old_solar * 0.7:
            return True, "Solar gain dropped by more than 30%."
        old_score = float(previous.get("best_route_score", 0))
        new_score = float(current.get("alternate_route_score", old_score))
        if old_score > 0 and new_score > old_score * 1.15:
            return True, "Alternate route score improved by more than 15%."
        return False, "No meaningful change; continue current route."
