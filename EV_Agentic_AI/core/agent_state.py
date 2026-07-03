"""Shared state objects for FAST-SAR agent orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from utils.types import ChargingPlan, DecisionSummary, Location, RoutePlan, SolarPrediction, WeatherPrediction


@dataclass(frozen=True)
class DriverRequest:
    message: str
    origin: Location | None = None
    destination: Location | None = None
    battery_soc_pct: float = 72.0
    vehicle_speed_kmh: float = 55.0
    road_gradient_pct: float = 1.0
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass(frozen=True)
class ExecutionPlan:
    intent: str
    agents: list[str]
    reason: str
    parallel_groups: list[list[str]] = field(default_factory=list)


@dataclass(frozen=True)
class AgentResult:
    agent_name: str
    payload: Any
    source: str = "computed"
    execution_time_ms: float = 0.0
    cache_hit: bool = False


@dataclass(frozen=True)
class RouteScore:
    route_name: str
    score: float
    solar_gain_kwh: float
    battery_remaining_pct: float
    charging_score: float
    travel_time_score: float
    rain_penalty: float
    traffic_penalty: float
    distance_penalty: float
    explanation: str
    solar_potential_window_kwh: float = 0.0


@dataclass(frozen=True)
class FastSARResult:
    request: DriverRequest
    plan: ExecutionPlan
    weather: WeatherPrediction | None = None
    solar: SolarPrediction | None = None
    routes: list[RoutePlan] = field(default_factory=list)
    charging: ChargingPlan | None = None
    route_scores: list[RouteScore] = field(default_factory=list)
    selected_route: RoutePlan | None = None
    decision_summary: DecisionSummary | None = None
    assistant_message: str = ""
    notification: str = ""
    agents_activated: list[str] = field(default_factory=list)
    execution_time_ms: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    replan_required: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)
