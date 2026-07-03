"""Planner agent that selects only required agents for FAST-SAR."""

from __future__ import annotations

from agents.base_agent import AgentProfile, BaseEVAgent
from core.agent_state import ExecutionPlan


class PlannerAgent(BaseEVAgent):
    profile = AgentProfile(
        role="Planner Agent",
        goal="Select the smallest useful set of agents for a driver request.",
        backstory="A workflow planner that keeps agentic routing fast by avoiding unnecessary tools.",
    )

    def plan(self, intent: str) -> ExecutionPlan:
        if intent == "route_planning":
            agents = [
                "WeatherAgent",
                "SolarAgent",
                "TrafficAgent",
                "BatteryAgent",
                "ChargingAgent",
                "RouteDecisionAgent",
                "ReflectionAgent",
                "NotificationAgent",
                "ConversationAgent",
            ]
            groups = [["WeatherAgent", "SolarAgent", "TrafficAgent", "BatteryAgent"], ["ChargingAgent"], ["RouteDecisionAgent"]]
            return ExecutionPlan(intent, agents, "Full route planning needs weather, solar, traffic, battery, charging, and route scoring.", groups)
        if intent == "weather_query":
            return ExecutionPlan(intent, ["WeatherAgent", "ConversationAgent"], "Weather question only needs weather and explanation.", [["WeatherAgent"]])
        if intent == "solar_query":
            return ExecutionPlan(intent, ["SolarAgent", "ConversationAgent"], "Solar question only needs solar estimation and explanation.", [["SolarAgent"]])
        if intent == "battery_query":
            return ExecutionPlan(intent, ["BatteryAgent", "ConversationAgent"], "Battery question only needs range and SOC analysis.", [["BatteryAgent"]])
        if intent == "charging_query":
            return ExecutionPlan(intent, ["BatteryAgent", "ChargingAgent", "ConversationAgent"], "Charging question needs battery margin and charging recommendation.", [["BatteryAgent"], ["ChargingAgent"]])
        if intent == "traffic_query":
            return ExecutionPlan(intent, ["TrafficAgent", "ConversationAgent"], "Traffic question only needs route traffic context.", [["TrafficAgent"]])
        if intent == "emergency":
            return ExecutionPlan(intent, ["NotificationAgent", "ConversationAgent"], "Emergency request should notify immediately.", [["NotificationAgent"]])
        return ExecutionPlan(intent, ["ConversationAgent"], "General chat does not require route agents.", [["ConversationAgent"]])
