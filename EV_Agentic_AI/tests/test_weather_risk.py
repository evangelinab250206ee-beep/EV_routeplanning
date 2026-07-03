import unittest

from core.weather_risk import classify_rain_impact, max_risk_label, weather_source_label
from utils.types import WeatherPrediction


class WeatherRiskTests(unittest.TestCase):
    def test_low_rain_impact(self):
        weather = WeatherPrediction(29, 65, 8, 2.0, 25, weather_description="clear sky")
        self.assertEqual(classify_rain_impact(weather), "Low")

    def test_moderate_rain_impact(self):
        weather = WeatherPrediction(28, 82, 32, 3.0, 60, weather_description="cloudy")
        self.assertEqual(classify_rain_impact(weather), "Moderate")

    def test_high_rain_impact(self):
        weather = WeatherPrediction(26, 92, 68, 8.0, 85, rainfall_mm=3.0, weather_description="moderate rain")
        self.assertEqual(classify_rain_impact(weather), "High")

    def test_rain_now_is_never_low(self):
        weather = WeatherPrediction(27, 88, 5, 2.0, 35, rainfall_mm=0.2, weather_description="light rain", is_raining=True)
        self.assertEqual(classify_rain_impact(weather), "Moderate")

    def test_route_risk_not_below_weather_risk(self):
        self.assertEqual(max_risk_label("Low", "Moderate"), "Moderate")

    def test_offline_weather_source_warning_label(self):
        weather = WeatherPrediction(28, 70, 20, 3.0, 45, source="heuristic", weather_description="offline estimate")
        self.assertIn("Offline estimate", weather_source_label(weather))


if __name__ == "__main__":
    unittest.main()
