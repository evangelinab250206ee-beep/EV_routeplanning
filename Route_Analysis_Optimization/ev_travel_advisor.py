"""Agentic EV travel-planning advisor for the Streamlit dashboard.

This layer does not replace the existing prediction modules. It reads their
outputs, checks the trip like a driver-assistance system, and turns the numbers
into actionable travel guidance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _fmt_route(route: str) -> str:
    return route.replace("_", " ").title()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _classify_battery(final_battery_percent: float) -> tuple[str, str]:
    if final_battery_percent >= 35:
        return "Comfortable", "Battery reserve is healthy for this trip."
    if final_battery_percent >= 20:
        return "Moderate", "Battery reserve is usable, but avoid aggressive driving."
    if final_battery_percent >= 10:
        return "Caution", "Battery reserve is low. Plan a charging stop or reduce speed."
    return "Critical", "Battery reserve is very low. Do not start without charging or changing route assumptions."


def _classify_weather(risk: float) -> tuple[str, str]:
    if risk < 0.25:
        return "Low", "Weather risk is low along most of the route."
    if risk < 0.50:
        return "Moderate", "Some cloud/rain impact is expected. Keep a battery margin."
    if risk < 0.75:
        return "High", "Weather may reduce solar gain and driving efficiency."
    return "Severe", "Weather risk is high. Consider delaying departure or choosing the safest route."


def _classify_solar(solar_kwh: float, energy_kwh: float) -> tuple[str, str]:
    contribution = 100 * solar_kwh / max(energy_kwh, 1e-6)
    if contribution >= 8:
        return "Strong", f"Solar contributes about {contribution:.1f}% of consumed energy."
    if contribution >= 3:
        return "Useful", f"Solar contributes about {contribution:.1f}% of consumed energy."
    return "Limited", f"Solar contributes about {contribution:.1f}% of consumed energy."


def _find_route_peak(frame: pd.DataFrame, column: str) -> dict[str, float]:
    if column not in frame.columns or frame.empty:
        return {"distance_km": 0.0, "value": 0.0}
    index = frame[column].astype(float).idxmax()
    return {
        "distance_km": round(_safe_float(frame.loc[index, "cumulative_distance_km"]), 2),
        "value": round(_safe_float(frame.loc[index, column]), 2),
    }


def _make_alerts(best_row: pd.Series, best_frame: pd.DataFrame) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    battery = _safe_float(best_row.get("final_battery_remaining_percent"))
    weather = _safe_float(best_row.get("average_weather_risk"))
    elevation_gain = _safe_float(best_row.get("total_elevation_gain_m"))
    solar = _safe_float(best_row.get("total_solar_energy_kwh"))

    if battery < 20:
        alerts.append({
            "level": "warning",
            "title": "Low battery margin",
            "message": "Final battery is below 20%. Add a charging buffer or reduce average speed.",
        })
    if weather >= 0.50:
        alerts.append({
            "level": "warning",
            "title": "Weather risk",
            "message": "Cloud/rain risk may reduce solar gain and increase trip uncertainty.",
        })
    if elevation_gain > 1200:
        alerts.append({
            "level": "info",
            "title": "Elevation demand",
            "message": "This route has significant climb. Elevation is included in the EV energy model.",
        })
    if solar < 0.5:
        alerts.append({
            "level": "info",
            "title": "Limited solar support",
            "message": "Solar energy is small for this trip. Treat it as range assistance, not primary energy.",
        })

    if not best_frame.empty and "battery_remaining_percent" in best_frame:
        low_points = best_frame[best_frame["battery_remaining_percent"] < 20]
        if not low_points.empty:
            first = low_points.iloc[0]
            alerts.append({
                "level": "warning",
                "title": "Battery drops below 20%",
                "message": f"Battery first drops below 20% near {first['cumulative_distance_km']:.1f} km.",
            })

    if not alerts:
        alerts.append({
            "level": "success",
            "title": "Trip looks feasible",
            "message": "No major battery, solar, weather, or elevation warning was detected.",
        })
    return alerts


def generate_travel_advice(
    comparison: pd.DataFrame,
    recommendation: dict,
    route_frames: dict[str, pd.DataFrame],
    departure_label: str,
    start_city: str,
    destination_city: str,
) -> dict[str, Any]:
    """Create an agentic EV travel-planner response from model outputs."""
    ranked = comparison.sort_values("route_score", ascending=False).reset_index(drop=True)
    best_route = str(recommendation.get("best_route", ranked.iloc[0]["route"]))
    best_row = ranked[ranked["route"] == best_route].iloc[0] if best_route in ranked["route"].values else ranked.iloc[0]
    best_frame = route_frames.get(best_route, pd.DataFrame())

    battery_percent = _safe_float(best_row.get("final_battery_remaining_percent"))
    weather_risk = _safe_float(best_row.get("average_weather_risk"))
    solar_kwh = _safe_float(best_row.get("total_solar_energy_kwh"))
    energy_kwh = _safe_float(best_row.get("total_energy_consumed_kwh"))
    travel_time = _safe_float(best_row.get("estimated_travel_time_hours"))
    distance = _safe_float(best_row.get("total_distance_km"))

    battery_level, battery_note = _classify_battery(battery_percent)
    weather_level, weather_note = _classify_weather(weather_risk)
    solar_level, solar_note = _classify_solar(solar_kwh, energy_kwh)

    if len(ranked) > 1:
        second = ranked.iloc[1]
        score_gap = _safe_float(best_row.get("route_score")) - _safe_float(second.get("route_score"))
        comparison_note = (
            f"{_fmt_route(best_route)} beats {_fmt_route(str(second['route']))} by "
            f"{score_gap:.3f} score points."
        )
    else:
        comparison_note = "Only one route was available for comparison."

    peak_weather = _find_route_peak(best_frame, "weather_risk")
    peak_solar = _find_route_peak(best_frame, "solar_solar_power_w")
    max_elevation = _find_route_peak(best_frame, "elevation_m")
    alerts = _make_alerts(best_row, best_frame)

    driving_strategy = [
        "Keep acceleration smooth and avoid unnecessary high-speed bursts.",
        "Use regenerative braking on downhill sections where possible.",
        "If weather risk rises, preserve battery by reducing cruise speed by 5-10 km/h.",
    ]
    if solar_level in {"Strong", "Useful"}:
        driving_strategy.append("Prefer daylight travel windows because the solar panel meaningfully assists range.")
    else:
        driving_strategy.append("Do not rely on solar for major range extension on this route; keep a charging buffer.")
    if battery_percent < 25:
        driving_strategy.append("Plan at least one charging stop before the final quarter of the trip.")

    executive_summary = (
        f"For {start_city} to {destination_city}, departing {departure_label}, "
        f"the advisor recommends {_fmt_route(best_route)}. Expected battery remaining is "
        f"{battery_percent:.1f}%, solar gain is {solar_kwh:.2f} kWh, travel time is "
        f"{travel_time:.2f} hours, and weather risk is {weather_level.lower()}."
    )

    return {
        "assistant_name": "SolarEV Travel Advisor",
        "trip": {
            "start": start_city,
            "destination": destination_city,
            "departure": departure_label,
            "distance_km": round(distance, 2),
            "travel_time_hours": round(travel_time, 2),
        },
        "recommended_route": best_route,
        "executive_summary": executive_summary,
        "decision_reason": comparison_note,
        "battery_assessment": {"level": battery_level, "note": battery_note, "final_percent": round(battery_percent, 2)},
        "solar_assessment": {"level": solar_level, "note": solar_note, "gain_kwh": round(solar_kwh, 3)},
        "weather_assessment": {"level": weather_level, "note": weather_note, "risk_score": round(weather_risk, 3)},
        "route_insights": {
            "highest_weather_risk": peak_weather,
            "peak_solar_power": peak_solar,
            "maximum_elevation": max_elevation,
        },
        "alerts": alerts,
        "driving_strategy": driving_strategy,
        "ranked_routes": ranked.to_dict(orient="records"),
    }


def answer_trip_question(question: str, advice: dict[str, Any]) -> str:
    """Small offline Q&A layer for common EV travel-planner questions."""
    q = question.lower().strip()
    route = _fmt_route(str(advice["recommended_route"]))
    if not q:
        return "Ask me about battery, solar gain, weather risk, route choice, or driving strategy."
    if any(word in q for word in ["why", "best", "recommend"]):
        return f"{route} is recommended because {advice['decision_reason']} {advice['executive_summary']}"
    if "battery" in q or "charge" in q:
        battery = advice["battery_assessment"]
        return f"Battery status is {battery['level']}: {battery['note']} Final expected battery is {battery['final_percent']:.1f}%."
    if "solar" in q or "sun" in q:
        solar = advice["solar_assessment"]
        return f"Solar support is {solar['level']}: {solar['note']} Total expected gain is {solar['gain_kwh']:.2f} kWh."
    if "weather" in q or "rain" in q or "cloud" in q:
        weather = advice["weather_assessment"]
        peak = advice["route_insights"]["highest_weather_risk"]
        return f"Weather risk is {weather['level']}: {weather['note']} Peak risk is near {peak['distance_km']} km."
    if "speed" in q or "drive" in q or "strategy" in q:
        return "Recommended driving strategy: " + " ".join(advice["driving_strategy"])
    if "time" in q:
        trip = advice["trip"]
        return f"Expected travel time is {trip['travel_time_hours']:.2f} hours for about {trip['distance_km']:.1f} km."
    return (
        "I can help interpret the trip. Try asking: 'Why is this route best?', "
        "'Is the battery enough?', 'How much solar do we get?', or 'What is the weather risk?'"
    )


def save_advisor_outputs(advice: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    """Save JSON and Markdown advisor reports."""
    output = Path(output_dir)
    json_path = output / "ev_travel_advisor.json"
    md_path = output / "ev_travel_advisor.md"
    json_path.write_text(json.dumps(advice, indent=2), encoding="utf-8")

    lines = [
        "# EV Assistance Travel Planner",
        "",
        f"**Recommended route:** {_fmt_route(advice['recommended_route'])}",
        "",
        advice["executive_summary"],
        "",
        "## Assessments",
        f"- Battery: {advice['battery_assessment']['level']} — {advice['battery_assessment']['note']}",
        f"- Solar: {advice['solar_assessment']['level']} — {advice['solar_assessment']['note']}",
        f"- Weather: {advice['weather_assessment']['level']} — {advice['weather_assessment']['note']}",
        "",
        "## Alerts",
    ]
    for alert in advice["alerts"]:
        lines.append(f"- {alert['title']}: {alert['message']}")
    lines.extend(["", "## Driving Strategy"])
    for item in advice["driving_strategy"]:
        lines.append(f"- {item}")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
