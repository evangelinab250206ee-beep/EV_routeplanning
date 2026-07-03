from datetime import datetime
import unittest

from agents.decision_agent import DecisionAgent
from agents.energy_agent import EnergyAgent
from agents.weather_agent import WeatherAgent
from utils.sensors import parse_sensor_line
from utils.types import Location, WeatherPrediction


class AgentTests(unittest.TestCase):
    def test_energy_prediction_positive(self):
        prediction = EnergyAgent().predict(55, 80, 2, 30, 25)
        self.assertGreater(prediction.consumption_kwh_per_100km, 0)
        self.assertGreater(prediction.remaining_range_km, 0)
        self.assertGreater(prediction.energy_required_kwh, 0)

    def test_weather_prediction_has_expected_bounds(self):
        prediction = WeatherAgent().predict(Location(12.9716, 77.5946), datetime(2026, 6, 23, 14))
        self.assertGreaterEqual(prediction.rain_probability_pct, 0)
        self.assertLessEqual(prediction.rain_probability_pct, 100)
        self.assertGreaterEqual(prediction.cloud_cover_pct, 0)
        self.assertLessEqual(prediction.cloud_cover_pct, 100)

    def test_rain_impact_low(self):
        weather = WeatherPrediction(29, 70, 8, 2.0, 25, weather_description="clear sky")
        self.assertEqual(DecisionAgent._weather_risk(weather), "Low")

    def test_rain_impact_moderate_when_raining_now(self):
        weather = WeatherPrediction(
            27,
            88,
            18,
            3.0,
            65,
            rainfall_mm=0.4,
            weather_main="Rain",
            weather_description="light rain",
            is_raining=True,
        )
        self.assertEqual(DecisionAgent._weather_risk(weather), "Moderate")

    def test_rain_impact_high_for_monsoon_conditions(self):
        weather = WeatherPrediction(
            26,
            92,
            66,
            8.0,
            85,
            rainfall_mm=3.0,
            weather_main="Rain",
            weather_description="moderate rain",
            forecast_rain_probability_pct=72,
            is_raining=True,
        )
        self.assertEqual(DecisionAgent._weather_risk(weather), "High")

    def test_decision_agent_produces_route(self):
        summary = DecisionAgent().decide(Location(12.9716, 77.5946), Location(13.0358, 77.5970), 75)
        self.assertGreater(summary.route.distance_km, 0)
        self.assertGreater(summary.energy.energy_required_kwh, 0)
        self.assertIn(summary.weather_risk, {"Low", "Moderate", "High"})
        self.assertGreaterEqual(len(summary.route.traffic_segments), 1)
        self.assertGreaterEqual(len(summary.route.waypoints), 2)
        self.assertGreaterEqual(len(summary.route.steps), 1)
        self.assertGreaterEqual(len(summary.route.traffic_segments[0].path), 2)
        self.assertGreaterEqual(len(summary.route_alternatives), 5)
        self.assertIn("Fastest Route", {route.route_name for route in summary.route_alternatives})
        self.assertIn("Maximum Solar Gain Route", {route.route_name for route in summary.route_alternatives})
        self.assertIn("Heavy Traffic Alternative", {route.route_name for route in summary.route_alternatives})

    def test_solar_aware_route_options_exist(self):
        try:
            from dashboard.app import best_route_option, route_options
        except ModuleNotFoundError as exc:
            self.skipTest(f"Dashboard dependency not installed: {exc}")
        summary = DecisionAgent().decide(Location(12.9716, 77.5946), Location(13.0358, 77.5970), 75)
        options = route_options(summary)
        names = {option["name"] for option in options}
        self.assertIn("Maximum Solar Gain Route", names)
        for option in options:
            self.assertIn("solar_score", option)
            self.assertIn("cloud", option)
            self.assertIn("rain", option)
            self.assertGreaterEqual(option["solar"], 0)
        self.assertIn(best_route_option(summary)["name"], names)

    def test_dashboard_route_options_use_canonical_rain_impact(self):
        try:
            from dashboard.app import route_options
        except ModuleNotFoundError as exc:
            self.skipTest(f"Dashboard dependency not installed: {exc}")
        summary = DecisionAgent().decide(Location(12.9716, 77.5946), Location(13.0358, 77.5970), 75)
        rainy_weather = WeatherPrediction(26, 90, 18, 3.0, 72, rainfall_mm=0.3, weather_description="light rain", is_raining=True)
        rainy_summary = summary.__class__(
            summary.route,
            rainy_weather,
            summary.solar,
            summary.energy,
            summary.charging,
            DecisionAgent._weather_risk(rainy_weather),
            summary.estimated_battery_remaining_pct,
            summary.route_alternatives,
        )
        for option in route_options(rainy_summary):
            self.assertEqual(option["rain_impact"], "Moderate")

    def test_parse_sensor_json_line(self):
        reading = parse_sensor_line(
            '{"lat":12.97,"lon":77.59,"temperature":30,"humidity":60,"voltage":360,"current":18,"speed":42,"soc":71}'
        )
        self.assertEqual(reading.location.latitude, 12.97)
        self.assertEqual(reading.battery_soc_pct, 71)

    def test_parse_sensor_csv_line(self):
        reading = parse_sensor_line("12.97,77.59,30,60,360,18,42,71")
        self.assertEqual(reading.vehicle_speed_kmh, 42)
