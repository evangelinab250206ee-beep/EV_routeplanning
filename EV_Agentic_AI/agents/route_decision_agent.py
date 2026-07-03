"""Route decision agent using FAST-SAR route scoring."""

from __future__ import annotations

from agents.base_agent import AgentProfile, BaseEVAgent
from config.settings import settings
from core.agent_state import RouteScore
from core.route_scoring import score_routes
from core.weather_risk import classify_rain_impact, rain_impact_reason
from utils.types import ChargingPlan, RoutePlan, SolarPrediction, WeatherPrediction


class RouteDecisionAgent(BaseEVAgent):
    profile = AgentProfile(
        role="Route Decision Agent",
        goal="Select the best solar-aware route using FAST-SAR scoring.",
        backstory="A decision specialist balancing solar gain, rain risk, battery safety, charging, and ETA.",
    )

    def decide(
        self,
        routes: list[RoutePlan],
        weather: WeatherPrediction,
        solar: SolarPrediction,
        charging: ChargingPlan,
        current_soc_pct: float,
    ) -> tuple[RoutePlan | None, list[RouteScore], str]:
        scores = score_routes(routes, weather, solar, charging, current_soc_pct, settings.usable_battery_kwh)
        if not scores:
            return None, [], "No route options available."
        best = scores[0]
        selected = next((route for route in routes if route.route_name == best.route_name), routes[0])
        fastest = max(scores, key=lambda score: score.travel_time_score, default=best)
        solar_delta = best.solar_gain_kwh - fastest.solar_gain_kwh
        battery_delta = best.battery_remaining_pct - fastest.battery_remaining_pct
        explanation = (
            f"{best.route_name} selected because it has the best FAST-SAR score ({best.score:.1f}/100). "
            f"{rain_impact_reason(weather)} Trip solar recovery is {best.solar_gain_kwh:.2f} kWh "
            f"({solar_delta:+.2f} kWh versus fastest), arrival battery is {best.battery_remaining_pct:.0f}% "
            f"({battery_delta:+.0f}% versus fastest), and rain impact is {classify_rain_impact(weather)}."
        )
        return selected, scores, explanation
