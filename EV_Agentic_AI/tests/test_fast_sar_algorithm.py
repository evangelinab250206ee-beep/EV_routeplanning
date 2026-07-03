import unittest

from agents.planner_agent import PlannerAgent
from agents.reflection_agent import ReflectionAgent
from agents.triage_agent import TriageAgent
from core.agent_state import DriverRequest
from core.cache_manager import CacheManager
from core.fast_sar_algorithm import FastSARAlgorithm
from utils.types import Location


class FastSARTests(unittest.TestCase):
    def test_triage_classifies_weather(self):
        self.assertEqual(TriageAgent().classify("Will it rain ahead?"), "weather_query")

    def test_planner_avoids_unneeded_agents(self):
        plan = PlannerAgent().plan("weather_query")
        self.assertIn("WeatherAgent", plan.agents)
        self.assertNotIn("ChargingAgent", plan.agents)

    def test_reflection_triggers_on_high_rain(self):
        trigger, reason = ReflectionAgent().should_replan({"rain_impact": "Low"}, {"rain_impact": "High"})
        self.assertTrue(trigger)
        self.assertIn("Rain", reason)

    def test_cache_manager_hits_fresh_entry(self):
        cache = CacheManager()
        cache.set("weather:test", {"ok": True}, 60)
        self.assertEqual(cache.get("weather:test"), {"ok": True})
        self.assertEqual(cache.stats()["hits"], 1)

    def test_fast_sar_weather_query_uses_subset_agents(self):
        result = FastSARAlgorithm().run(
            DriverRequest("Will it rain?", origin=Location(12.0, 76.0), destination=Location(12.1, 76.1))
        )
        self.assertEqual(result.plan.intent, "weather_query")
        self.assertIn("WeatherAgent", result.plan.agents)
        self.assertNotIn("RouteDecisionAgent", result.plan.agents)

    def test_fast_sar_selected_route_matches_top_score(self):
        result = FastSARAlgorithm().run(
            DriverRequest("Find best route", origin=Location(12.0, 76.0), destination=Location(12.08, 76.08), battery_soc_pct=75)
        )
        self.assertIsNotNone(result.selected_route)
        self.assertGreaterEqual(len(result.route_scores), 1)
        self.assertEqual(result.selected_route.route_name, result.route_scores[0].route_name)
        self.assertEqual(result.decision_summary.route.route_name, result.selected_route.route_name)


if __name__ == "__main__":
    unittest.main()
