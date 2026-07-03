import unittest

from core.route_scoring import estimate_solar_gain_kwh, rain_penalty, score_routes
from utils.types import ChargingPlan, Location, RoutePlan, SolarPrediction, WeatherPrediction


class RouteScoringTests(unittest.TestCase):
    def test_rain_penalty_uses_actual_rain(self):
        weather = WeatherPrediction(26, 90, 10, 3, 60, rainfall_mm=0.5, weather_description="light rain", is_raining=True)
        self.assertGreaterEqual(rain_penalty(weather), 55)

    def test_score_routes_returns_best_score(self):
        start = Location(1, 1)
        end = Location(1.2, 1.2)
        routes = [
            RoutePlan(start, end, 40, 50, [start, end], 7, route_name="Fastest Route"),
            RoutePlan(start, end, 45, 58, [start, end], 7.5, route_name="Maximum Solar Gain Route"),
        ]
        weather = WeatherPrediction(29, 70, 12, 2, 30)
        solar = SolarPrediction(850, 0.46)
        scores = score_routes(routes, weather, solar, ChargingPlan(False), 72)
        self.assertEqual(len(scores), 2)
        self.assertGreaterEqual(scores[0].score, scores[1].score)

    def test_short_trip_solar_gain_uses_trip_duration(self):
        start = Location(1, 1)
        end = Location(1.05, 1.05)
        route = RoutePlan(start, end, 8, 14, [start, end], 1.2, route_name="Maximum Solar Gain Route")
        weather = WeatherPrediction(29, 65, 5, 2, 20, weather_description="clear sky")
        solar = SolarPrediction(850, 0.46)
        gain = estimate_solar_gain_kwh(route, solar, weather, 0.95)
        self.assertGreater(gain, 0)
        self.assertLess(gain, 0.25)


if __name__ == "__main__":
    unittest.main()
