"""Battery agent for route-specific destination SOC estimates."""

from __future__ import annotations

from agents.base_agent import AgentProfile, BaseEVAgent
from config.settings import settings
from utils.types import RoutePlan, WeatherPrediction


class BatteryAgent(BaseEVAgent):
    profile = AgentProfile(
        role="Battery Agent",
        goal="Predict battery remaining and warn about low-SOC arrivals.",
        backstory="An EV range analyst that accounts for weather, traffic, and solar recovery.",
    )

    def estimate(
        self,
        route: RoutePlan,
        current_soc_pct: float,
        solar_gain_kwh: float = 0.0,
        traffic_delay_min: float = 0.0,
        weather: WeatherPrediction | None = None,
    ) -> dict[str, float | bool | str]:
        weather_penalty = 1.0
        if weather and weather.weather_description:
            weather_penalty += 0.04 if weather.rainfall_mm > 0 else 0
            weather_penalty += min(0.08, weather.wind_speed_mps / 160)
        traffic_penalty_kwh = traffic_delay_min * 0.015
        energy_used = route.energy_required_kwh * weather_penalty + traffic_penalty_kwh
        net_energy = max(0.0, energy_used - solar_gain_kwh)
        battery_used_pct = net_energy / settings.usable_battery_kwh * 100
        arrival_soc = max(0.0, current_soc_pct - battery_used_pct)
        return {
            "arrival_soc_pct": arrival_soc,
            "energy_used_kwh": energy_used,
            "solar_gain_kwh": solar_gain_kwh,
            "low_battery_warning": arrival_soc < 20,
            "message": "Battery may fall below safe threshold." if arrival_soc < 20 else "Battery margin is safe.",
        }
