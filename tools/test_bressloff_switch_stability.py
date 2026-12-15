import unittest

import numpy as np
from scipy.linalg import null_space

import bressloff_switch_stability as study


class SwitchStabilityTests(unittest.TestCase):
    def test_response_metric_projection_removes_translation_components(self):
        class A:
            p = 2
            def lift(self, x):
                return x
        a = A()
        slope = np.ones((2, 2))
        t = [np.array([[1., 0.], [0., 0.]]), np.array([[0., 0.], [0., 1.]])]
        v = [np.array([[2., 3.], [4., 5.]])]
        result = study.metric_project(a, slope, v, t)[0]
        self.assertAlmostEqual(study.response_inner(a, slope, t[0], result), 0.)
        self.assertAlmostEqual(study.response_inner(a, slope, t[1], result), 0.)

    def test_ritz_values_are_explicitly_trial_witnesses(self):
        report = study.assemble([])
        self.assertTrue(report["calibration_claim_allowed"] is False)
        self.assertTrue(report["limits"][0].startswith("Ritz values are trial-subspace quotients"))
        self.assertIn("true-spectrum", report["public_claim_level"])

    def test_ritz_nullspace_is_orthogonal_even_for_nonunit_coordinates(self):
        coords = np.array([[2.0, -1.0, .5]])
        complement = null_space(coords)
        self.assertLess(np.linalg.norm(coords @ complement), 1.e-14)
        self.assertEqual(complement.shape, (3, 2))

    def test_positive_witness_is_not_called_an_exact_eigenvalue(self):
        report = study.assemble([])
        self.assertIn("no true-spectrum claim", report["public_claim_level"])

    def test_general_quadratures_include_both_parts_of_three_waves(self):
        class H:
            mode = np.zeros((2, 2, 1))
            waves = np.arange(12, dtype=float).reshape(3, 4) + 1j
        values = study.critical_quadratures(H())
        self.assertEqual(len(values), 6)
        self.assertEqual(values[0].shape, H.mode.shape)


if __name__ == "__main__":
    unittest.main()
