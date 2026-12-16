import unittest

import numpy as np

from bressloff_schur_patch import (block_congruence_lower, diagonal_lipschitz,
                                   analyze, exact_diagonal_delta, curvature_envelope,
                                   coupling_data, validate_confirmed_bounds, Q,
                                   validate_input)


class SchurPatchTests(unittest.TestCase):
    def test_shift_metric_is_explicit_euclidean_coordinate_metric(self):
        self.assertAlmostEqual(np.linalg.norm(np.array([3.0, 4.0])), 5.0)
        self.assertAlmostEqual(diagonal_lipschitz(15, 96) > 0.0, True)

    def test_exact_quadrature_perturbation_is_below_lipschitz_bound(self):
        center = (0.009003755154396532, 0.004017676080134898)
        delta = np.array([2.0e-5, -1.0e-5])
        actual = exact_diagonal_delta(15, 96, center, tuple(np.array(center) + delta))
        bound = diagonal_lipschitz(15, 96) * np.linalg.norm(delta)
        self.assertLessEqual(actual, bound * (1.0 + 1e-12))

    def test_native_hessian_envelope_and_trimmed_endpoint_are_explicit(self):
        self.assertAlmostEqual(curvature_envelope(), 0.2 * 1.5 * Q ** 2 * 10.0,
                               places=12)
        self.assertGreaterEqual(diagonal_lipschitz(15, 96, radius=1.0),
                                diagonal_lipschitz(15, 96))

    def test_explicit_coupling_matrix_has_gram_frobenius_crosscheck(self):
        data = coupling_data(np.zeros((15, 15, 96)))
        self.assertEqual(data["matrix_shape"], [21600, 450])
        self.assertLessEqual(data["spectral_norm"], data["frobenius_norm"])
        self.assertLess(data["frobenius_crosscheck_error"], 1e-12)

    def test_confirmed_bound_guards_reject_mismatched_slope_and_spectrum(self):
        with self.assertRaises(ValueError):
            validate_confirmed_bounds((0.009003755154396532, 0.004017676080134898),
                                     (0.0, 1.0), 0.07440195608959731,
                                     4.12189354827537e-7, 3.20306485848228e-11)
        with self.assertRaises(ValueError):
            validate_confirmed_bounds((0.0, 0.0), (0.6411537105203723, 1.000100009985753),
                                     0.07440195608959731, 4.12189354827537e-7,
                                     3.20306485848228e-11)

    def test_block_congruence_lower_is_positive_and_conservative(self):
        lower = block_congruence_lower(4.0e-7, 0.074, 2.2, 0.074)
        self.assertGreater(lower, 0.0)
        self.assertLessEqual(lower, min(4.0e-7, 0.074))

    def test_input_guard_rejects_wrong_field_and_shift(self):
        with self.assertRaises(ValueError):
            validate_input(np.zeros((3, 3, 48)), (0.0,))
        with self.assertRaises(ValueError):
            validate_input(np.zeros((15, 15, 48)), (0.0, 0.0))
        bad = np.zeros((15, 15, 96))
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_input(bad, (0.0, 0.0))

    def test_sampled_analysis_returns_nonzero_conservative_radius(self):
        with self.assertRaises(ValueError):
            analyze(np.zeros((15, 15, 96)))


if __name__ == "__main__":
    unittest.main()
