import math
import unittest

import numpy as np

import bressloff_translation_cutoff as study


class CutoffTests(unittest.TestCase):
    def test_schedule_matches_production_orders(self):
        self.assertEqual(study.schedule(study.Q_DEFAULT, 33), 297)
        self.assertEqual(study.schedule(study.Q_DEFAULT, 21), 188)

    def test_lattice_derivative_matches_finite_difference(self):
        q = study.Q_DEFAULT
        i, j = 14.0, -2.0
        t, _ = np.polynomial.legendre.leggauss(297)
        phi = math.pi * (0 / 96 + t[37] / 3.0)
        du = np.array([q * math.cos(phi), q * (-.5 * math.cos(phi) + math.sqrt(.75) * math.sin(phi))])
        h = 1.0e-7
        base = study.geometry(q, np.array([i]), np.array([j]), (0., 0.))
        plus = study.geometry(q, np.array([i]), np.array([j]), (h, -h))
        minus = study.geometry(q, np.array([i]), np.array([j]), (-h, h))
        exact = (du[0] - du[1])
        numerical = ((plus[0][0] * math.cos(phi) + plus[1][0] * math.sin(phi)) -
                     (minus[0][0] * math.cos(phi) + minus[1][0] * math.sin(phi))) / (2 * h)
        self.assertAlmostEqual(numerical, exact, delta=1.0e-8)
        self.assertAlmostEqual(base[0][0] * math.cos(phi) + base[1][0] * math.sin(phi),
                               10.0000014368045, places=9)

    def test_all_node_rule_is_one_full_copy(self):
        left, right, _, _ = study.production_window(np.array([0.]), np.array([0.]), 96, 297)
        self.assertEqual(int(left[0, 7]), 297)
        self.assertEqual(int(right[0, 7]), 594)

    def test_n33_crossing_and_inversion(self):
        row = study.study()
        self.assertLess(row["witness"]["distance"], study.DISK)
        self.assertTrue(row["bracket"]["membership_changed"])
        self.assertTrue(row["bracket"]["global_retained_count_changed"])
        self.assertEqual(row["inversion_pair"]["exact_interval_mismatch_count"], 0)
        self.assertTrue(row["inversion_pair"]["pair_check_passed"])

    def test_release_metadata_and_clearance(self):
        clearance = study.angular_padding_clearance()
        self.assertAlmostEqual(clearance["minimum_abs_radius_minus_cutoff"],
                               0.03601757392637, delta=2.0e-14)
        self.assertAlmostEqual(clearance["clearance_after_shift_disk"],
                               0.03597209515, delta=2.0e-11)
        self.assertTrue(clearance["single_periodic_copy_guaranteed"])
        self.assertLess(clearance["angular_width_upper"], math.pi)

        row = study.study(27)
        required = ("model_family", "source_key", "implementation_status",
                    "public_claim_level", "rights_status")
        self.assertTrue(all(key in row for key in required))
        self.assertFalse(row["calibration_claim_allowed"])
        self.assertFalse(row["stability_claim_allowed"])
        self.assertFalse(row["eigenvalue_claim"])
        self.assertFalse(row["continuum_inference"])
        self.assertIn("N27/M96", row["scope"][0])


if __name__ == "__main__":
    unittest.main()
