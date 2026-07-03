"""FAST-SAR: Fast Solar-Aware Agentic Routing Algorithm."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from time import perf_counter
from typing import Callable

from agents.battery_agent import BatteryAgent
from agents.charging_agent import ChargingAgent
from agents.conversation_agent import ConversationAgent
from agents.memory_agent import MemoryAgent
from agents.notification_agent import NotificationAgent
from agents.planner_agent import PlannerAgent
from agents.reflection_agent import ReflectionAgent
from agents.route_agent import RouteAgent
from agents.route_decision_agent import RouteDecisionAgent
from agents.solar_agent import SolarAgent
from agents.traffic_agent import TrafficAgent
from agents.triage_agent import TriageAgent
from agents.weather_agent import WeatherAgent
from config.settings import settings
from core.agent_state import DriverRequest, FastSARResult
from core.cache_manager import CacheManager
from core.metrics import MetricsCollector
from core.weather_risk import classify_rain_impact
from utils.types import ChargingPlan, DecisionSummary, EnergyPrediction, RoutePlan


class FastSARAlgorithm:
    """Fast agent orchestration for solar-aware EV routing.

    FAST-SAR improves speed by classifying intent, selecting only needed agents,
    caching repeated API-like results, running independent agents in parallel,
    and re-planning only on meaningful events.
    """

    def __init__(self, cache: CacheManager | None = None, memory: MemoryAgent | None = None) -> None:
        self.cache = cache or CacheManager()
        self.memory = memory or MemoryAgent()
        self.triage = TriageAgent()
        self.planner = PlannerAgent()
        self.weather = WeatherAgent()
        self.solar = SolarAgent()
        self.route = RouteAgent()
        self.traffic = TrafficAgent()
        self.battery = BatteryAgent()
        self.charging = ChargingAgent()
        self.decision = RouteDecisionAgent()
        self.reflection = ReflectionAgent()
        self.notification = NotificationAgent()
        self.conversation = ConversationAgent()

    def run(self, request: DriverRequest) -> FastSARResult:
        started = perf_counter()
        metrics = MetricsCollector()
        intent = self.triage.classify(request.message)
        plan = self.planner.plan(intent)
        route_options: list[RoutePlan] = []
        weather = None
        solar = None
        traffic = {}
        charging_plan: ChargingPlan | None = None
        assistant_message = ""
        notification = ""
        selected_route = None
        route_scores = []
        decision_summary = None

        agent_tasks: dict[str, Callable] = {}
        if "WeatherAgent" in plan.agents and request.origin:
            agent_tasks["WeatherAgent"] = lambda: self._cached(
                f"weather:{request.origin.latitude:.3f}:{request.origin.longitude:.3f}",
                600,
                lambda: self.weather.predict(request.origin, request.timestamp),
            )
        if "SolarAgent" in plan.agents and request.origin:
            def solar_task():
                local_weather = weather or agent_results.get("WeatherAgent") or self.weather.predict(request.origin, request.timestamp)
                return self._cached(
                    f"solar:{request.origin.latitude:.3f}:{request.origin.longitude:.3f}:{int(local_weather.cloud_cover_pct)}",
                    900,
                    lambda: self.solar.predict(request.origin, request.timestamp, local_weather.cloud_cover_pct),
                )
            agent_tasks["SolarAgent"] = solar_task

        agent_results = {}
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {}
            for name in ("WeatherAgent",):
                if name in agent_tasks:
                    with metrics.time_agent(name):
                        futures[name] = executor.submit(agent_tasks[name])
            for name, future in futures.items():
                agent_results[name] = future.result()
        weather = agent_results.get("WeatherAgent")

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {}
            if "SolarAgent" in agent_tasks:
                futures["SolarAgent"] = executor.submit(agent_tasks["SolarAgent"])
            if "BatteryAgent" in plan.agents:
                futures["BatteryAgent"] = executor.submit(lambda: {"current_soc_pct": request.battery_soc_pct})
            for name, future in futures.items():
                with metrics.time_agent(name):
                    agent_results[name] = future.result()
        solar = agent_results.get("SolarAgent")

        if intent == "route_planning":
            if not request.origin or not request.destination:
                assistant_message = "Please provide both origin and destination for route planning."
            elif weather and solar:
                with metrics.time_agent("RouteAgent"):
                    initial_consumption = 15.0
                    route_options = self._cached(
                        f"routes:{request.origin.latitude:.3f}:{request.origin.longitude:.3f}:{request.destination.latitude:.3f}:{request.destination.longitude:.3f}",
                        300,
                        lambda: self.route.plan_alternatives(request.origin, request.destination, weather, initial_consumption),
                    )
                with metrics.time_agent("TrafficAgent"):
                    traffic = self.traffic.analyze(route_options)
                selected_for_charging = route_options[0]
                remaining_range = settings.usable_battery_kwh * request.battery_soc_pct / 100 / 0.15
                with metrics.time_agent("ChargingAgent"):
                    charging_plan = self.charging.recommend(request.battery_soc_pct, selected_for_charging, remaining_range)
                with metrics.time_agent("RouteDecisionAgent"):
                    selected_route, route_scores, decision_text = self.decision.decide(route_options, weather, solar, charging_plan, request.battery_soc_pct)
                if selected_route:
                    best_score = route_scores[0]
                    battery_used_pct = max(0.0, (selected_route.energy_required_kwh - best_score.solar_gain_kwh) / settings.usable_battery_kwh * 100)
                    arrival_soc = max(0.0, request.battery_soc_pct - battery_used_pct)
                    remaining_range = max(0.0, settings.usable_battery_kwh * arrival_soc / 100 / 0.15)
                    energy_required = max(0.0, selected_route.energy_required_kwh - best_score.solar_gain_kwh)
                    consumption = energy_required / selected_route.distance_km * 100 if selected_route.distance_km else 0.0
                    energy = EnergyPrediction(consumption, remaining_range, energy_required, "fast_sar")
                    decision_summary = DecisionSummary(
                        selected_route,
                        weather,
                        solar,
                        energy,
                        charging_plan,
                        classify_rain_impact(weather),
                        arrival_soc,
                        route_options,
                    )
                    current = {
                        "rain_impact": decision_summary.weather_risk,
                        "battery_soc_pct": arrival_soc,
                        "traffic_delay_min": traffic.get(selected_route.route_name, {}).get("delay_min", 0),
                        "solar_gain_kwh": best_score.solar_gain_kwh,
                        "best_route_score": best_score.score,
                    }
                    previous = self.memory.context.get("last_trip_state", {})
                    with metrics.time_agent("ReflectionAgent"):
                        replan_required, replan_reason = self.reflection.should_replan(previous, current)
                    self.memory.update(last_trip_state=current, selected_route=selected_route.route_name)
                    with metrics.time_agent("NotificationAgent"):
                        notification = self.notification.notify(replan_reason, replan_reason if replan_required else "", self.memory)
                    with metrics.time_agent("ConversationAgent"):
                        assistant_message = self.conversation.explain(decision_text)
                else:
                    notification = ""
        else:
            notification = ""
            assistant_message = self._simple_response(intent, weather, solar, request)

        elapsed = (perf_counter() - started) * 1000
        metrics.fast_sar_time_ms = elapsed
        metrics.traditional_all_agent_time_ms = self._estimate_all_agent_time(metrics)
        route_score_dicts = [score.__dict__ for score in route_scores]
        return FastSARResult(
            request=request,
            plan=plan,
            weather=weather,
            solar=solar,
            routes=route_options,
            charging=charging_plan,
            route_scores=route_scores,
            selected_route=selected_route,
            decision_summary=decision_summary,
            assistant_message=assistant_message,
            notification=notification,
            agents_activated=metrics.agents_activated,
            execution_time_ms=elapsed,
            cache_hits=self.cache.hits,
            cache_misses=self.cache.misses,
            metrics=metrics.export(route_score_dicts, self.cache.stats()),
        )

    def _cached(self, key: str, ttl_seconds: int, compute: Callable):
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        value = compute()
        self.cache.set(key, value, ttl_seconds)
        return value

    @staticmethod
    def _weather_risk(weather) -> str:
        return classify_rain_impact(weather)

    @staticmethod
    def _estimate_all_agent_time(metrics: MetricsCollector) -> float:
        measured = sum(metrics.agent_times_ms.values())
        activated = max(1, len(metrics.agent_times_ms))
        all_agents = 9
        return measured / activated * all_agents

    @staticmethod
    def _simple_response(intent: str, weather, solar, request: DriverRequest) -> str:
        if intent == "weather_query" and weather:
            return f"Rain impact is {FastSARAlgorithm._weather_risk(weather)} with {weather.rain_probability_pct:.0f}% rain probability and {weather.rainfall_mm:.1f} mm rainfall."
        if intent == "solar_query" and solar:
            return f"Estimated solar irradiance is {solar.irradiance_w_m2:.0f} W/m2 and solar power is {solar.solar_power_kw:.2f} kW."
        if intent == "battery_query":
            return f"Current battery is {request.battery_soc_pct:.0f}%."
        if intent == "emergency":
            return "I can help. Pull over safely if possible and contact emergency support."
        return "I can help with route, weather, solar, battery, charging, or traffic questions."
