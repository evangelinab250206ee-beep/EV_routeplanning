"""FAST-SAR solar-aware route scoring."""

from __future__ import annotations

from utils.types import ChargingPlan, RoutePlan, SolarPrediction, WeatherPrediction

from core.agent_state import RouteScore
from core.weather_risk import rain_penalty_value


def normalize_inverse(value: float, best: float, worst: float) -> float:
    if worst <= best:
        return 100.0
    return max(0.0, min(100.0, 100 * (worst - value) / (worst - best)))


def rain_penalty(weather: WeatherPrediction) -> float:
    return rain_penalty_value(weather)


def traffic_penalty(route: RoutePlan) -> float:
    severe = sum(1 for segment in route.traffic_segments if segment.status in {"slow", "congested"})
    return min(100.0, severe / max(1, len(route.traffic_segments)) * 100)


def estimate_solar_gain_kwh(
    route: RoutePlan,
    solar: SolarPrediction,
    weather: WeatherPrediction,
    exposure_factor: float = 0.8,
    duration_hours: float | None = None,
) -> float:
    roof_area_m2 = 2.5
    panel_efficiency = 0.22
    hours = max(0.02, duration_hours if duration_hours is not None else route.travel_time_min / 60)
    cloud_factor = max(0.18, 1 - weather.cloud_cover_pct / 120)
    rain_factor = max(0.2, 1 - rain_penalty(weather) / 140)
    irradiance = max(0.0, solar.irradiance_w_m2)
    return irradiance * roof_area_m2 * panel_efficiency * hours * cloud_factor * rain_factor * exposure_factor / 1000


def estimate_solar_potential_window_kwh(
    route: RoutePlan,
    solar: SolarPrediction,
    weather: WeatherPrediction,
    exposure_factor: float = 0.8,
    window_hours: float = 4.0,
) -> float:
    return estimate_solar_gain_kwh(route, solar, weather, exposure_factor, duration_hours=window_hours)


def score_routes(
    routes: list[RoutePlan],
    weather: WeatherPrediction,
    solar: SolarPrediction,
    charging: ChargingPlan,
    starting_soc_pct: float,
    battery_kwh: float = 45.0,
) -> list[RouteScore]:
    if not routes:
        return []
    max_solar = max(estimate_solar_gain_kwh(route, solar, weather, exposure_factor(route)) for route in routes) or 1
    min_time = min(route.travel_time_min for route in routes)
    max_time = max(route.travel_time_min for route in routes)
    min_distance = min(route.distance_km for route in routes)
    max_distance = max(route.distance_km for route in routes)
    scores: list[RouteScore] = []
    for route in routes:
        solar_gain = estimate_solar_gain_kwh(route, solar, weather, exposure_factor(route))
        solar_window = estimate_solar_potential_window_kwh(route, solar, weather, exposure_factor(route))
        battery_used_pct = max(0.0, (route.energy_required_kwh - solar_gain) / battery_kwh * 100)
        battery_remaining = max(0.0, starting_soc_pct - battery_used_pct)
        solar_gain_score = min(100.0, solar_gain / max_solar * 100)
        battery_safety_score = min(100.0, battery_remaining)
        charging_score = 90.0 if not charging.required else 60.0 if charging.stops else 25.0
        travel_score = normalize_inverse(route.travel_time_min, min_time, max_time)
        rain = rain_penalty(weather)
        traffic = traffic_penalty(route)
        distance = 100 - normalize_inverse(route.distance_km, min_distance, max_distance)
        score = (
            0.25 * solar_gain_score
            + 0.25 * battery_safety_score
            + 0.15 * charging_score
            + 0.15 * travel_score
            - 0.10 * rain
            - 0.07 * traffic
            - 0.03 * distance
        )
        explanation = (
            f"{route.route_name} scored {score:.1f}: trip solar {solar_gain:.2f} kWh, "
            f"arrival battery {battery_remaining:.0f}%, rain penalty {rain:.0f}, traffic penalty {traffic:.0f}."
        )
        scores.append(
            RouteScore(
                route.route_name,
                max(0.0, min(100.0, score)),
                solar_gain,
                battery_remaining,
                charging_score,
                travel_score,
                rain,
                traffic,
                distance,
                explanation,
                solar_window,
            )
        )
    return sorted(scores, key=lambda item: item.score, reverse=True)


def exposure_factor(route: RoutePlan) -> float:
    name = route.route_name.lower()
    if "solar" in name:
        return 0.95
    if "weather" in name:
        return 0.82
    if "efficient" in name:
        return 0.78
    return 0.68
