import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_spatial_holdout as holdout


class SpatialHoldoutTests(unittest.TestCase):
    def setUp(self):
        root = Path(os.environ.get("BRESSLOFF_SOURCE_ROOT", Path.cwd()))
        self.forecast = root / "reports/bressloff-forecast-score.json"
        self.backtest = root / "reports/bressloff-spatial-backtest.json"

    def test_frozen_lf_hashes_and_seven_unique_forecasts(self):
        loaded = holdout.load_frozen_inputs(self.forecast, self.backtest)
        self.assertEqual(loaded["forecast_lf_sha256"], "686b081e854c5790d51caef26caef1eead4a824b832de2509fa75c77d584ffac")
        self.assertEqual(loaded["backtest_lf_sha256"], "7f331694b33600d6ec16082ed4dcde0cdf65e3a47128cf8a91e0f892fda71bee")
        self.assertEqual(set(loaded["forecasts"]["first"]), {
            "constant", "power_p0.25", "power_p0.5", "power_p0.75",
            "inverse", "power_p1.5", "power_p2"})
        self.assertNotIn("power_p1", loaded["forecasts"]["first"])

    def test_scores_459_only_and_keeps_423_as_anchor(self):
        loaded = holdout.load_frozen_inputs(self.forecast, self.backtest)
        step = {"rows": {
            "423-first": {"n": 423, "m": 96, "field_sha256": "field423", "rate": -3.8669e-7, "radius": 5e-12},
            "423-neighbor": {"n": 423, "m": 96, "field_sha256": "field423", "rate": -2.1213e-6, "radius": 3e-12},
            "459-first": {"n": 459, "m": 96, "field_sha256": "field459", "rate": -3.8648e-7, "radius": 6e-12},
            "459-neighbor": {"n": 459, "m": 96, "field_sha256": "field459", "rate": -2.1199e-6, "radius": 4e-12},
        }}
        result = holdout.score_holdout(loaded, step)
        self.assertEqual(result["scored_target"], 459)
        self.assertTrue(result["fit_exclusion"]["excluded_423_from_fitting"])
        self.assertEqual(len(result["modes"]["first"]["forecasts"]), 7)
        self.assertIn("signed_miss", result["modes"]["first"]["forecasts"]["inverse"])
        self.assertIn("input_sensitivity", result["modes"]["first"]["forecasts"]["inverse"])
        self.assertIn("anchor_423", result["modes"]["first"])

    def test_adjacent_and_cumulative_responses_are_reported(self):
        loaded = holdout.load_frozen_inputs(self.forecast, self.backtest)
        rows = {
            "423-first": {"n": 423, "m": 96, "field_sha256": "a", "rate": -3.8669e-7, "radius": 5e-12},
            "423-neighbor": {"n": 423, "m": 96, "field_sha256": "a", "rate": -2.1213e-6, "radius": 3e-12},
            "459-first": {"n": 459, "m": 96, "field_sha256": "b", "rate": -3.8648e-7, "radius": 6e-12},
            "459-neighbor": {"n": 459, "m": 96, "field_sha256": "b", "rate": -2.1199e-6, "radius": 4e-12},
        }
        result = holdout.score_holdout(loaded, {"rows": rows})
        response = result["modes"]["first"]["responses"]
        self.assertIn("observed_adjacent_423_to_459", response)
        self.assertIn("observed_cumulative_351_to_459", response)
        self.assertIn("predicted_adjacent_423_to_459", response["predictions"]["inverse"])

    def test_rejects_missing_rows_or_mismatched_mode_fields(self):
        loaded = holdout.load_frozen_inputs(self.forecast, self.backtest)
        with self.assertRaises(ValueError):
            holdout.score_holdout(loaded, {"rows": {}})
        rows = {key: {"n": int(key.split("-")[0]), "m": 96,
                      "field_sha256": "same", "rate": -1e-6, "radius": 1e-12}
                for key in ("423-first", "423-neighbor", "459-first", "459-neighbor")}
        rows["459-neighbor"]["field_sha256"] = "different"
        with self.assertRaises(ValueError):
            holdout.score_holdout(loaded, {"rows": rows})

    def test_cli_is_relative_and_report_is_deferred(self):
        self.assertIn("--spatial-step-459 reports/bressloff-spatial-step-459.json", holdout.REPRODUCIBLE_CLI)
        self.assertIn("--status Figure38-122/spatial_holdout/status.txt", holdout.REPRODUCIBLE_CLI)


if __name__ == "__main__":
    unittest.main()
