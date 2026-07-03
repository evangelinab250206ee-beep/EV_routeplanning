"""Traffic agent with route-level congestion estimates."""

from __future__ import annotations

from agents.base_agent import AgentProfile, BaseEVAgent
from utils.types import RoutePlan


class TrafficAgent(BaseEVAgent):
    profile = AgentProfile(
        role="Traffic Agent",
        goal="Estimate route congestion and traffic delay.",
        backstory="A lightweight traffic analyst using route duration and segment status.",
    )

    def analyze(self, routes: list[RoutePlan]) -> dict[str, dict[str, float | str]]:
        output: dict[str, dict[str, float | str]] = {}
        for route in routes:
            ideal_minutes = route.distance_km / 55 * 60
            delay = max(0.0, route.travel_time_min - ideal_minutes)
            heavy_segments = sum(1 for segment in route.traffic_segments if segment.status in {"slow", "congested"})
            if delay >= 15 or heavy_segments >= 2:
                level = "High"
            elif delay >= 6 or heavy_segments == 1:
                level = "Moderate"
            else:
                level = "Low"
            output[route.route_name] = {"delay_min": delay, "congestion_level": level}
        return output
