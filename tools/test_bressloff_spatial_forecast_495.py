"""Unittest coverage for the portable blinded forecast contract."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import bressloff_spatial_forecast_495 as forecast


class ForecastTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [
            {"n": 243, "m": 96, "rate": 2.0, "radius": 0.1, "field_sha256": "a" * 64},
            {"n": 279, "m": 96, "rate": 1.5, "radius": 0.1, "field_sha256": "b" * 64},
            {"n": 315, "m": 96, "rate": 1.25, "radius": 0.1, "field_sha256": "c" * 64},
        ]

    def test_weighted_fit_and_tail_denominators(self) -> None:
        result = forecast.fit(self.rows, "inverse", 495)
        self.assertEqual(result["model"], "inverse")
        self.assertGreater(result["numerical_uncertainty"], 0.0)
        self.assertEqual(result["relative_tail_denominators"]["N459_to_N495"], "abs(predicted_N495)")
        self.assertEqual(result["relative_tail_denominators"]["N495_to_model_limit"], "abs(model_limit)")
        self.assertIn("not an individual-input bound", result["sensitivity_0p1_percent"]["interpretation"])

    def test_invalid_rows_are_rejected(self) -> None:
        invalid = [dict(self.rows[0], radius=0.0)]
        with self.assertRaises(ValueError):
            forecast.fit(invalid, "constant", 495)
        invalid = [dict(self.rows[0], field_sha256="short")]
        with self.assertRaises(ValueError):
            forecast.fit(invalid, "constant", 495)

    def test_invalid_digest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bressloff-cross-budget.json"
            path.write_text("{}", encoding="utf-8", newline="\n")
            with self.assertRaises(ValueError):
                forecast.validate_input_contract(path)

    def test_frozen_forecasts_and_rolling_prefixes(self) -> None:
        output = TOOLS.parent / "reports" / "bressloff-spatial-forecast-495.json"
        self.assertTrue(output.is_file(), "generate the deterministic report before running tests")
        data = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(data["frozen_n459_control"]["first"]["max_abs_error"], 0.0)
        self.assertEqual(data["frozen_n459_control"]["neighbor"]["max_abs_error"], 0.0)
        for mode in forecast.MODES:
            self.assertEqual(list(data["modes"][mode]["rolling_one_step_holdouts"]), ["N423", "N459"])
            for target in ("N423", "N459"):
                self.assertEqual(set(data["modes"][mode]["rolling_one_step_holdouts"][target]), set(forecast.MODELS))

    def test_portable_provenance_and_restrictive_metadata(self) -> None:
        output = TOOLS.parent / "reports" / "bressloff-spatial-forecast-495.json"
        data = json.loads(output.read_text(encoding="utf-8"))
        for item in data["provenance"]["inputs"].values():
            self.assertTrue(item["path"].startswith("reports/"))
            self.assertNotIn("\\", item["path"])
            self.assertEqual(len(item["lf_sha256"]), 64)
        serialized = output.read_text(encoding="utf-8")
        self.assertNotIn("S:/", serialized)
        self.assertNotIn("C:/", serialized)
        self.assertFalse(data["provenance"]["forbidden_n495_or_newer_read"])
        self.assertFalse(data["provenance"]["future_data_read"])
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertFalse(data["stability_claim_allowed"])


if __name__ == "__main__":
    unittest.main()
