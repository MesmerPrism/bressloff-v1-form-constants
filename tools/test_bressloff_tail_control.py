import unittest

import numpy as np

import bressloff_tail_control as t
import bressloff_joint as joint


class TailControlTests(unittest.TestCase):
    def test_complement_mask_excludes_low_modes_and_translations(self):
        low, high = t.mode_masks(11, 3)
        self.assertEqual(low.shape, (11, 11))
        self.assertEqual(int(low.sum()), 49)
        self.assertEqual(int((low & high).sum()), 0)
        self.assertEqual(int((low | high).sum()), 121)
        self.assertTrue(low[5, 5])

    def test_schur_scalar_bound_has_expected_formula(self):
        out = t.schur_bound(low_gap=0.25, coupling=0.03, low_margin=0.1)
        self.assertAlmostEqual(out["remainder"], 0.03**2 / 0.25)
        self.assertAlmostEqual(out["corrected_margin"], 0.1 - 0.03**2 / 0.25)
        self.assertTrue(out["certified"])

    def test_dense_block_validation_matches_matrix_free_blocks(self):
        rng = np.random.default_rng(42)
        field = t.synthetic_field(7, 4, rng)
        result = t.small_grid_validation(field, cutoff=2)
        self.assertLess(result["matrix_free_error"], 1e-11)
        self.assertGreater(result["high_dimension"], 0)
        self.assertEqual(result["translation_modes"], "not measured")

    def test_continuous_tail_uses_joint_bound_and_schedule_error(self):
        radius=100.
        result=t.continuous_high_bound(radius, 1.e-8)
        self.assertAlmostEqual(result["angular_bound"], joint.tail_multiplier(radius))
        self.assertAlmostEqual(result["finite_bound"], joint.tail_multiplier(radius)+1.e-8)

    def test_high_radius_reaches_beyond_any_retained_band(self):
        result=t.minimum_high_radius(99, 0.009003755154396532, 0.004017676080134898,
                                    1.0036017573926368)
        self.assertGreater(result["global_integer_radius"], 0.)
        self.assertAlmostEqual(result["finite_radius"], result["global_integer_radius"], places=12)
        self.assertGreaterEqual(result["global_integer_radius"], result["finite_radius"])

    def test_midpoint_bound_controls_actual_selfadjoint_off_block(self):
        rng=np.random.default_rng(7)
        field=t.synthetic_field(7,4,rng)
        result=t.selfadjoint_small_grid(field, cutoff=2, shift=(.2,-.1))
        self.assertLessEqual(result["off_block_norm"], result["midpoint_bound"]+1.e-12)
        self.assertTrue(result["selfadjoint"])


if __name__ == "__main__":
    unittest.main()
