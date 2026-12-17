import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_midpoint_radius as radius


BASE = {"mu_max": 1.0, "N": 45, "M": 72, "maxcol": 0.01, "bias": 0.2}


class RadiusTests(unittest.TestCase):
    def test_constants_and_direct_pass(self):
        constants = radius.calculate_constants(mu_max=BASE["mu_max"], n=BASE["N"], m=BASE["M"],
                                               maxcol=BASE["maxcol"], bias=BASE["bias"])
        self.assertAlmostEqual(constants["D2"], 4 / (3 * math.sqrt(3) * .96))
        got = radius.evaluate_clearance(s=1.0, tau=1.0, eta=1e-8, constants=constants)
        self.assertEqual(got["status"], "pass")
        self.assertGreater(got["contraction_margin"], 0)

    def test_h_column_scan_is_streaming_scalar(self):
        maxcol = radius.max_angular_column([[1, 2], [3, 4]], [[0, 0], [1, -1]])
        self.assertAlmostEqual(maxcol, math.sqrt(20))

    def test_generated_h_diag_layout_is_flattened(self):
        n, m = 5, 2
        diagonal = [[[0.0, 0.0] for _ in range(n // 2 + 1)] for _ in range(n)]
        diagonal[2][1] = [1.0, -1.0]
        got = radius.max_angular_column([[1, 2], [3, 4]], diagonal)
        self.assertAlmostEqual(got, math.sqrt(20))

    def test_equality_is_a_genuine_threshold_failure(self):
        constants = {"C": 2.0}
        got = radius.evaluate_clearance(s=1.0, tau=1.0, eta=0.5, constants=constants)
        self.assertEqual(got["status"], "threshold_failure")
        self.assertFalse(got["conditions"]["s_tau_gt_threshold"])

    def test_invalid_inputs_are_distinct(self):
        got = radius.evaluate_row({"s": 1, "tau": 1, "eta": 0, "constants": {"C": 1}})
        self.assertEqual(got["status"], "invalid_input")

    def test_gap_is_falsified_before_global_pass(self):
        row = dict(BASE, s=1.0, smin=1.0, schur_margin=0.5, tau=1.0, eta=1e-8)
        got = radius.evaluate_interval([dict(row, lo=-2, hi=0), dict(row, lo=0.1, hi=2)])
        self.assertEqual(got["status"], "missing_interval")
        self.assertEqual(got["gap"], [0, 0.1])

    def test_closed_touching_rows_can_pass_uniformly(self):
        row = dict(BASE, s=1.0, smin=1.0, schur_margin=0.5, tau=1.0, eta=1e-8)
        got = radius.evaluate_interval([dict(row, lo=-2, hi=0), dict(row, lo=0, hi=2)])
        self.assertEqual(got["status"], "pass")

    def test_failed_row_is_not_missing_interval(self):
        row = dict(BASE, s=1.0, smin=1.0, schur_margin=0.5, tau=1.0, eta=1.0)
        got = radius.evaluate_interval([dict(row, lo=-2, hi=2)])
        self.assertEqual(got["status"], "failed_diagnostic")

    def test_rows_pass_but_global_radius_fails(self):
        first = dict(BASE, maxcol=0.01, smin=1.0, schur_margin=0.5, tau=1.0, eta=0.1)
        second = dict(BASE, maxcol=0.326, smin=1.0, schur_margin=0.5, tau=1.0, eta=0.0001)
        got = radius.evaluate_interval([dict(first, lo=-2, hi=0), dict(second, lo=0, hi=2)])
        self.assertEqual(got["status"], "global_threshold_failure")
        self.assertTrue(all(row["diagnostic"]["status"] == "pass" for row in got["rows"]))

    def test_one_ulp_short_endpoint_is_missing(self):
        row = dict(BASE, smin=1.0, schur_margin=0.5, tau=1.0, eta=1e-8)
        got = radius.evaluate_interval([dict(row, lo=-2, hi=2 - math.ulp(2.0))])
        self.assertEqual(got["status"], "missing_interval")

    def test_out_of_range_row_is_validated_even_when_skipped(self):
        row = dict(BASE, smin=0.0, schur_margin=0.5, tau=1.0, eta=1e-8)
        got = radius.evaluate_interval([dict(row, lo=-3, hi=-2),
                                        dict(row, smin=1.0, lo=-2, hi=2)])
        self.assertEqual(got["status"], "invalid_input")


if __name__ == "__main__":
    unittest.main()
