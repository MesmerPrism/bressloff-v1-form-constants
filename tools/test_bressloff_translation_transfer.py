import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from bressloff_translation_transfer import (
    full_lower_bound,
    graph_lift_h,
    h_change_bound,
    interpolation_constant,
    slope_lipschitz,
)


class TransferMathTests(unittest.TestCase):
    def test_adjacent_bins_cover_the_entire_interval_once(self):
        from bressloff_translation_transfer import interval_pairs
        cuts = (0.0105, 0.012, 0.014, 0.015, 0.016)
        pairs = interval_pairs(cuts)
        self.assertIn((0.0105, 0.016), pairs)
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertTrue(set(zip(cuts, cuts[1:])).issubset(pairs))

    def test_invalid_complement_rejected(self):
        for rho in (1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                graph_lift_h(0.016, 1.87, 0.006, rho, 0.001)

    def test_interpolation_constant_is_one_on_cardinal_grid(self):
        self.assertAlmostEqual(interpolation_constant(33, [0]), 1.0, places=14)

    def test_slope_lipschitz_matches_requested_formula(self):
        bias = 0.01
        expected = 4.0 / (3.0 * math.sqrt(3.0) * (1.0 - bias * bias))
        self.assertAlmostEqual(slope_lipschitz(bias), expected, places=15)

    def test_h_change_bound_is_zero_for_zero_slope_change(self):
        self.assertEqual(h_change_bound(0.0, 0.2, 1.0, 1.0, 0.9), 0.0)

    def test_full_bound_can_fail_when_transfer_cost_exceeds_margin(self):
        self.assertLess(full_lower_bound(1.0, 0.01, 0.0, 1.0, 0.0, 0.0002), 0.0)

    def test_graph_lift_uses_distinct_w_and_reproduces_annulus_value(self):
        value = graph_lift_h(
            0.016, 1.8661176165516913, 0.006674114991115664,
            0.8267428634827632, 0.0013064679794212782,
        )
        self.assertAlmostEqual(value, 0.04690979651943, places=14)

    def test_graph_lift_negative_control_rejects_weighted_e_as_w(self):
        correct = graph_lift_h(0.016, 1.8661176165516913, 0.006674114991115664,
                               0.8267428634827632, 0.0013064679794212782)
        wrong = graph_lift_h(0.016, 0.006674114991115664, 0.006674114991115664,
                             0.8267428634827632, 0.0013064679794212782)
        self.assertGreater(correct - wrong, 0.02)


if __name__ == "__main__":
    unittest.main()
