"""Canonical weather-risk helpers shared by agents, scoring, and dashboard."""

from __future__ import annotations

from utils.types import WeatherPrediction


RAIN_TERMS = ("rain", "drizzle", "thunderstorm", "shower")
RISK_ORDER = {"Low": 0, "Moderate": 1, "High": 2}


def condition_has_rain(weather: WeatherPrediction) -> bool:
    condition = f"{weather.weather_main} {weather.weather_description}".lower()
    return any(term in condition for term in RAIN_TERMS)


def effective_rain_probability(weather: WeatherPrediction) -> float:
    return max(float(weather.rain_probability_pct), float(weather.forecast_rain_probability_pct))


def classify_rain_impact(weather: WeatherPrediction) -> str:
    """Classify rain impact with monsoon-safe routing thresholds.

    Detected rain is never allowed to be Low. Heavy rainfall, strong wind, or a
    high current/forecast probability escalates the route weather impact to High.
    """

    rain_probability = effective_rain_probability(weather)
    rain_now = bool(weather.is_raining) or weather.rainfall_mm > 0 or condition_has_rain(weather)

    if weather.rainfall_mm >= 2.5 or weather.wind_speed_mps >= 10 or rain_probability >= 60:
        return "High"
    if rain_now:
        return "Moderate"
    if rain_probability >= 25 or weather.cloud_cover_pct >= 70 or weather.wind_speed_mps >= 6:
        return "Moderate"
    return "Low"


def rain_impact_score(weather: WeatherPrediction) -> int:
    impact = classify_rain_impact(weather)
    base = {"Low": 10, "Moderate": 38, "High": 72}[impact]
    if weather.rainfall_mm > 0:
        base = max(base, min(90, 38 + int(weather.rainfall_mm * 12)))
    if weather.wind_speed_mps >= 6:
        base = max(base, min(90, int(weather.wind_speed_mps * 7)))
    return max(0, min(100, base))


def rain_penalty_value(weather: WeatherPrediction) -> float:
    impact = classify_rain_impact(weather)
    probability = effective_rain_probability(weather)
    penalty = max(probability, {"Low": 10.0, "Moderate": 38.0, "High": 72.0}[impact])
    if weather.is_raining or weather.rainfall_mm > 0 or condition_has_rain(weather):
        penalty = max(penalty, 55.0)
    penalty += weather.rainfall_mm * 8
    penalty += max(0.0, weather.wind_speed_mps - 5) * 3
    return max(0.0, min(100.0, penalty))


def rain_impact_reason(weather: WeatherPrediction) -> str:
    reasons: list[str] = []
    if weather.is_raining or condition_has_rain(weather):
        reasons.append("rain is currently detected")
    if weather.rainfall_mm > 0:
        reasons.append(f"rainfall is {weather.rainfall_mm:.1f} mm")
    if weather.cloud_cover_pct >= 70:
        reasons.append(f"cloud cover is {weather.cloud_cover_pct:.0f}%")
    if weather.wind_speed_mps >= 6:
        reasons.append(f"wind speed is {weather.wind_speed_mps:.1f} m/s")
    probability = effective_rain_probability(weather)
    if probability >= 25:
        reasons.append(f"rain probability is {probability:.0f}%")
    if not reasons:
        reasons.append("there is no active rain, cloud cover is low, and wind is weak")
    return f"Rain impact is {classify_rain_impact(weather)} because " + ", ".join(reasons) + "."


def weather_source_is_offline(weather: WeatherPrediction) -> bool:
    source = (weather.source or "").lower()
    description = (weather.weather_description or "").lower()
    return source in {"heuristic", "weather_random_forest"} or "offline" in description or "model" in description


def weather_source_label(weather: WeatherPrediction) -> str:
    if weather_source_is_offline(weather):
        return "Offline estimate - live weather unavailable"
    if weather.source == "openweathermap":
        return "Live OpenWeatherMap"
    return weather.source or "Weather estimate"


def max_risk_label(*labels: str) -> str:
    valid = [label for label in labels if label in RISK_ORDER]
    if not valid:
        return "Low"
    return max(valid, key=lambda label: RISK_ORDER[label])
