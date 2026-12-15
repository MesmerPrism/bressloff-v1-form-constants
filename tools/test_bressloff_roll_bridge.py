import unittest

import numpy as np

import bressloff_roll_bridge as study


class RollBridgeTests(unittest.TestCase):
    def test_negative_product_and_signed_ratio_are_preserved(self):
        amps = np.array([-.012, .004, .004])
        row = study.invariants(amps)
        self.assertEqual(row["product_class"], "negative")
        self.assertAlmostEqual(row["ratio"], -3.)
        self.assertAlmostEqual(row["overlap_amplitude"], .004)

    def test_schedule_starts_after_prior_roll_samples(self):
        ys = study.extension_schedule(.0032, .0064, 5)
        self.assertGreater(ys[0], .0032)
        self.assertEqual(len(ys), 5)
        self.assertTrue(all(a < b for a, b in zip(ys, ys[1:])))

    def test_failure_is_not_an_absence_claim(self):
        self.assertEqual(study.classify_attempt(False), "unresolved_numerical_boundary")
        self.assertEqual(study.classify_attempt(True), "stationary_candidate")

    def test_mesh_comparison_is_explicit(self):
        result = study.mesh_status(1.e-10, 1.e-9)
        self.assertEqual(result, "mesh_agreement")
        self.assertEqual(study.mesh_status(1.e-6, 1.e-8), "mesh_unresolved")

    def test_rate_bracket_is_not_a_branch_intersection(self):
        self.assertEqual(study.classify_crossing(-1.e-6, 2.e-6), "odd_stability_crossing")
        self.assertEqual(study.classify_crossing(-1.e-6, -2.e-6), "no_sign_change")

    def test_second_mode_share_uses_physical_perturbation(self):
        v = np.ones((5, 5, 2))
        physical = study.physical_perturbation(v)
        self.assertEqual(physical.shape, v.shape)
        self.assertTrue(np.isrealobj(physical))
