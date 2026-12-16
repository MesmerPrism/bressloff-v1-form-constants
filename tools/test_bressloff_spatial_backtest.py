import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import bressloff_spatial_backtest as backtest


class SpatialBacktestTests(unittest.TestCase):
    def test_loads_only_five_pre423_m96_points_and_frozen_prediction(self):
        source_root = Path(os.environ.get("BRESSLOFF_SOURCE_ROOT", Path.cwd()))
        series, frozen, metadata = backtest.load_evidence(
            source_root / "reports/bressloff-cross-budget.json",
            source_root / "reports/bressloff-refinement-budget.json",
            source_root / "reports/bressloff-spatial-tail.json",
        )
        self.assertEqual([r.n for r in series["first"]], [243, 279, 315, 351, 387])
        self.assertEqual([r.n for r in series["neighbor"]], [243, 279, 315, 351, 387])
        self.assertIn("first", frozen)
        self.assertEqual(metadata["m"], 96)
        self.assertFalse(metadata["future_data_read"])

    def test_nested_hindcasts_report_model_error_and_input_sensitivity(self):
        records = [
            backtest.RatePoint(243, "first", -3.8847e-7, 4e-12),
            backtest.RatePoint(279, "first", -3.8791e-7, 3e-12),
            backtest.RatePoint(315, "first", -3.8748e-7, 5e-12),
            backtest.RatePoint(351, "first", -3.8716e-7, 5e-12),
            backtest.RatePoint(387, "first", -3.8690e-7, 5e-12),
        ]
        result = backtest.backtest_series(records)
        self.assertEqual({x["target_n"] for x in result["hindcasts"]}, {351, 387})
        self.assertIn("numerical_input_sensitivity", result)
        self.assertIn("extrapolation_model_error", result)
        self.assertTrue(all("estimate_423" in x for x in result["models"]))
        self.assertTrue(all("estimate_459" in x for x in result["models"]))

    def test_score_rejects_nonfinite_and_bad_intervals(self):
        with self.assertRaises(ValueError):
            backtest.score_prediction(float("nan"), [-1.0, 1.0], 0.0)
        with self.assertRaises(ValueError):
            backtest.score_prediction(0.0, [1.0, -1.0], 0.0)
        with self.assertRaises(ValueError):
            backtest.score_prediction(0.0, [-1.0, 1.0], float("inf"))

    def test_inverse_error_attribution_is_separate_from_constant_baseline(self):
        records = [
            backtest.RatePoint(243, "first", -3.8847e-7, 4e-12),
            backtest.RatePoint(279, "first", -3.8791e-7, 3e-12),
            backtest.RatePoint(315, "first", -3.8748e-7, 5e-12),
            backtest.RatePoint(351, "first", -3.8716e-7, 5e-12),
            backtest.RatePoint(387, "first", -3.8690e-7, 5e-12),
        ]
        result = backtest.backtest_series(records)
        summary = result["hindcast_error_summary"]
        self.assertGreater(summary["constant_max_relative_error"], summary["inverse_max_relative_error"])
        self.assertLess(summary["inverse_max_relative_error_percent"], 0.01)
        self.assertGreater(summary["power_range_max_relative_error"], 0.0)

    def test_fixed_weight_sensitivity_matches_signed_endpoints(self):
        records = [
            backtest.RatePoint(243, "first", -3.8847e-7, 4e-12),
            backtest.RatePoint(279, "first", -3.8791e-7, 3e-12),
            backtest.RatePoint(315, "first", -3.8748e-7, 5e-12),
            backtest.RatePoint(351, "first", -3.8716e-7, 5e-12),
            backtest.RatePoint(387, "first", -3.8690e-7, 5e-12),
        ]
        sensitivity = backtest.backtest_series(records)["propagated_input_sensitivity"]
        for section, keys in (("full_window", ("N423", "N459", "asymptote")),
                              ("hindcasts", ("N351", "N387"))):
            for key in keys:
                entry = sensitivity[section][key]["inverse"]
                self.assertGreater(entry["worst_case"], 0.0)
                self.assertAlmostEqual(entry["worst_case"], entry["signed_endpoint_worst_case"], places=22)
        self.assertIn("influence_coefficients", sensitivity["full_window"]["N423"]["inverse"])

    def test_report_cli_uses_executable_relative_status_path(self):
        self.assertIn("--status Figure38-121/spatial_backtest/status.txt", backtest.REPRODUCIBLE_CLI)


if __name__ == "__main__":
    unittest.main()
