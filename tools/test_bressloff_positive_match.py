import json
import unittest
from pathlib import Path

import bressloff_positive_match as study


class PositiveMatchTests(unittest.TestCase):
    def test_contract_rejects_missing_hash_evidence(self):
        self.assertFalse(study.assemble([], {"format": "test"})["calibration_claim_allowed"])

    def test_targets_are_saved_alpha_subset(self):
        self.assertEqual(study.ALPHAS, (4.0, 6.0, 8.0, 10.0))

    def test_invalid_gain_is_not_silently_extrapolated(self):
        with self.assertRaises(ValueError):
            study.bracket([], 0.01)

    def test_phase_guard_rejects_large_complex_product_phase(self):
        self.assertFalse(study.phase_guard({"product_magnitude": 1.0, "product_phase": 0.2}))
        self.assertTrue(study.phase_guard({"product_magnitude": 1.0, "product_phase": 1.e-10}))

    def test_generated_report_guards_when_present(self):
        path = Path(__file__).parents[1] / "reports" / "bressloff-positive-match.json"
        if not path.exists():
            self.skipTest("generated report not present")
        report = json.loads(path.read_text())
        self.assertGreaterEqual(len(report["rows"]), 3)
        self.assertEqual(len(report["midpoints"]), 2)
        for row in report["rows"]:
            self.assertGreater(row["product_magnitude"], 0.0)
            self.assertGreater(row["ratio"], 1.2)
            self.assertLess(row["residual_3n"], 5e-12)
            self.assertLess(row["residual_5n"], 5e-12)
            self.assertTrue(row["hash_match"])
            self.assertIn("n31", row)
            self.assertLess(abs(row["n31"]["positive"]["metrics"]["product_phase"]), 1.e-8)
            self.assertLess(row["n31"]["positive"]["metrics"]["residual_3n"], 5.e-12)
            self.assertLess(row["n31"]["positive"]["metrics"]["residual_5n"], 5.e-12)
            self.assertLess(row["n31"]["switched"]["metrics"]["residual_3n"], 5.e-10)
            self.assertLess(row["n31"]["switched"]["metrics"]["residual_5n"], 5.e-10)
            for side in ("positive", "switched"):
                field = row["n31"][side]["field"]
                self.assertEqual(len(field["sha256"]), 64)
                self.assertEqual(field["shape"], [31, 31, 48])
        self.assertEqual([m["gain_pair"] for m in report["midpoints"]], [
            [report["rows"][1]["switched_gain"], report["rows"][2]["switched_gain"]],
            [report["rows"][2]["switched_gain"], report["rows"][3]["switched_gain"]]])
        for midpoint in report["midpoints"]:
            self.assertEqual(midpoint["grid"], "N31 M48")
            self.assertTrue(all(midpoint["branch_guards"].values()))
            self.assertLess(abs(midpoint["positive"]["product_phase"]), 1.e-8)
            self.assertLess(midpoint["positive"]["residual_3n"], 5.e-12)
            self.assertLess(midpoint["positive"]["residual_5n"], 5.e-12)
            self.assertLess(midpoint["switched"]["residual_3n"], 5.e-10)
            self.assertLess(midpoint["switched"]["residual_5n"], 5.e-10)
            self.assertIn("global_upper", midpoint["orbit_distance_1024"])
        quarter = report.get("quarter")
        if quarter is not None:
            self.assertTrue(quarter["seed_provenance"]["disk_hashes_verified"])
            self.assertEqual(quarter["grid"], "N31 M48")
            self.assertTrue(all(quarter["branch_guards"].values()))
            self.assertLess(abs(quarter["positive"]["product_phase"]), 1.e-8)
            self.assertLess(quarter["positive"]["residual_3n"], 5.e-10)
            self.assertLess(quarter["positive"]["residual_5n"], 5.e-10)
            self.assertLess(quarter["switched"]["residual_3n"], 5.e-10)
            self.assertLess(quarter["switched"]["residual_5n"], 5.e-10)
            comparison = quarter["comparison_to_near_equal_1024_brackets"]
            self.assertTrue(comparison["quarter_strictly_below_both"])
            self.assertLess(comparison["quarter_interval"][1], comparison["alpha8_interval"][0])
            self.assertLess(comparison["quarter_interval"][1], comparison["midpoint_6_8_interval"][0])
            for side in ("positive", "switched"):
                self.assertEqual(len(quarter["seed_provenance"][side]["sha256"]), 64)
                self.assertEqual(quarter["seed_provenance"][side]["shape"], [31, 31, 48])


if __name__ == "__main__":
    unittest.main()
