import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_schur_positive as positive


class SchurPositiveTests(unittest.TestCase):
    def test_dense_operator_inequality_and_commuting_equality(self):
        result = positive.dense_checks(seed=116, trials=8)
        self.assertTrue(result["passed"])
        self.assertLessEqual(result["max_eigenvalue_violation"], 2e-12)
        self.assertLessEqual(result["commuting_lhs_max_abs"], 2e-14)
        self.assertGreaterEqual(result["commuting_rhs_min_eigenvalue"], 0.0)

    def test_report_level_bound_fails_sufficient_margin(self):
        rows = positive.report_level_bound(Path(__file__).resolve().parents[1])
        self.assertEqual({row["n"] for row in rows}, {243, 279})
        for row in rows:
            for case in row["orientation_rows"]:
                self.assertEqual(case["witness"]["q"], 1.0036017573926368)
            self.assertEqual({x["orientation_count"] for x in row["orientation_rows"]}, {48, 96})
            for witness in row["orientation_rows"]:
                self.assertLess(witness["reduced_form_rayleigh_upper_bound"], 0.0)
                self.assertGreater(witness["minimum_delta_to_avoid_this_obstruction"], row["delta_uniform"])
                self.assertLessEqual(witness["witness"]["positive_midpoint_lateral_lower_bound"], witness["witness"]["lateral_rayleigh"] + 1e-13)

    def test_direct_small_quadrature_matches_validated_wider_symbol(self):
        for m in (48, 96):
            h = positive.hexagon.Hexagon("even", 11, m)
            direct = positive.direct_wider_symbol(h, [1.0], [0.0], positive.SHIFT, 96)[0, 0]
            validated = positive.wider.symbol(h, positive.np.array([1.0]), positive.np.array([0.0]), positive.SHIFT, 96)[0, 0]
            self.assertLessEqual(float(positive.np.max(positive.np.abs(direct - validated))), 2e-14)

    def test_report_metadata_and_reproducible_json(self):
        report = positive.build_report(Path(__file__).resolve().parents[1])
        self.assertEqual(report["format"], positive.FORMAT)
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertNotIn("coupling_squared_over_delta", json.dumps(report))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            out.write_text(json.dumps(report, indent=2) + "\n")
            self.assertEqual(json.loads(out.read_text())["format"], positive.FORMAT)


if __name__ == "__main__":
    unittest.main()
