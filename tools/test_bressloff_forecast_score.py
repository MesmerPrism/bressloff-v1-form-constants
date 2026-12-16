import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_forecast_score as score


class ForecastScoreTests(unittest.TestCase):
    def setUp(self):
        root = Path(os.environ.get("BRESSLOFF_SOURCE_ROOT", Path.cwd()))
        source_root = Path(os.environ.get("BRESSLOFF_FORECAST_SOURCE_ROOT", root))
        self.backtest = source_root / "reports/bressloff-spatial-backtest.json"
        if not self.backtest.exists():
            self.backtest = root / "reports/bressloff-spatial-backtest.json"
        self.tail = root / "reports/bressloff-spatial-tail.json"

    def test_schema_and_canonical_forecast_digest_are_frozen(self):
        loaded = score.load_forecast_sources(self.backtest, self.tail)
        self.assertEqual(loaded["backtest_digest"], "7a14f56604352c647d8fe212074bc3cdd2291fc9a4394439aa929828c5c2bb81")
        self.assertEqual(loaded["tail_digest"], "e91389f8a36f975b53318e7c29886f8fe3ba9f757e6ba39ad14ca256f696efb9")
        self.assertEqual(set(loaded["forecasts"]["first"]),
                         {"constant", "power_p0.25", "power_p0.5", "power_p0.75", "inverse", "power_p1.5", "power_p2"})
        self.assertNotIn("power_p1", loaded["forecasts"]["first"])

    def test_score_requires_finite_observation_and_reports_signed_input(self):
        loaded = score.load_forecast_sources(self.backtest, self.tail)
        step = {"rows": {
            "423-first": {"rate": -3.8667e-7, "radius": 2.0e-12},
            "423-neighbor": {"rate": -2.1213e-6, "radius": 2.0e-12},
        }}
        result = score.score_observations(loaded, step)
        entry = result["modes"]["first"]["targets"]["423"]["forecasts"]["inverse"]
        self.assertIn("signed_miss", entry)
        self.assertIn("input_sensitivity", entry)
        self.assertIn("compatible_with_data_radius", entry)
        hindcast_entry = result["modes"]["first"]["targets"]["351"]["forecasts"]["inverse"]
        self.assertAlmostEqual(hindcast_entry["estimate"], -3.8714260982959646e-7, places=21)
        with self.assertRaises(ValueError):
            score.score_observations(loaded, {"rows": {"423-first": {"rate": float("nan"), "radius": 1e-12}}})

    def test_compatibility_and_spread_exclude_duplicate_p1_and_label_459(self):
        loaded = score.load_forecast_sources(self.backtest, self.tail)
        step = {"rows": {
            "423-first": {"rate": -3.8667e-7, "radius": 2.0e-12},
            "423-neighbor": {"rate": -2.1213e-6, "radius": 2.0e-12},
        }}
        result = score.score_observations(loaded, step)
        summary = result["modes"]["first"]["targets"]["423"]["summary"]
        self.assertNotIn("power_p1", summary["models_scored"])
        self.assertIn("finite_limit_inference", summary)
        self.assertEqual(result["untested_targets"], [459])
        self.assertTrue(result["heuristic_forecasts_not_confidence_bands"])

    def test_cli_is_relative_and_requires_later_step_input(self):
        self.assertIn("--spatial-step reports/bressloff-spatial-step.json", score.REPRODUCIBLE_CLI)
        self.assertIn("--status Figure38-121/forecast_score/status.txt", score.REPRODUCIBLE_CLI)


if __name__ == "__main__":
    unittest.main()
