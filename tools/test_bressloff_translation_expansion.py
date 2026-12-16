import unittest

import numpy as np

from bressloff_translation_expansion import (
    N, M, SHIFT, diagonal_derivatives, finite_difference_check,
    validate_field, validate_shift, effective_second_order,
    third_directional_diagonal_bound, third_directional_factor,
    gaussian_third_max, raw_translation_columns,
)


class TranslationExpansionTests(unittest.TestCase):
    def test_input_guards_reject_wrong_shape_and_shift(self):
        with self.assertRaises(ValueError):
            validate_field(np.zeros((N, N, M - 1)))
        with self.assertRaises(ValueError):
            validate_shift((0.0, np.nan))

    def test_analytic_diagonal_derivatives_match_centered_difference(self):
        first, second = diagonal_derivatives(N, M, SHIFT)
        self.assertEqual(first.shape, (N * N, M, 2))
        self.assertEqual(second.shape, (N * N, M, 2, 2))
        check = finite_difference_check(N, M, SHIFT, 1.0e-5)
        self.assertLess(check["first_max_relative_error"], 2.0e-7)
        self.assertLess(check["second_max_relative_error"], 2.0e-5)

    def test_effective_expansion_rejects_nonorthonormal_basis(self):
        with self.assertRaises(ValueError):
            effective_second_order(np.zeros((4, 2)), np.eye(4), np.zeros((4, 4, 2)))

    def test_third_directional_envelope_is_finite_and_positive(self):
        grid = np.linspace(-8.0, 8.0, 1000001)
        scalar_grid = np.max(np.abs(grid * (3.0 - grid * grid) *
                                    np.exp(-0.5 * grid * grid)))
        self.assertAlmostEqual(scalar_grid, gaussian_third_max(), delta=1.0e-8)
        self.assertAlmostEqual(gaussian_third_max(), 1.38011904616, delta=2.0e-11)
        self.assertAlmostEqual(third_directional_factor(), 0.3714078884651304,
                               delta=2.0e-14)
        value = third_directional_diagonal_bound()
        self.assertTrue(np.isfinite(value))
        self.assertGreater(value, 0.0)
        self.assertAlmostEqual(value, 14.35243882141427, delta=2.0e-10)

    def test_translation_columns_keep_all_orientation_channels(self):
        field = np.zeros((N, N, M))
        field[1, 2, 7] = 1.0
        k = np.stack((np.tile(np.arange(N)[:, None], (1, N)),
                      np.tile(np.arange(N)[None, :], (N, 1))))
        columns = raw_translation_columns(field, k)
        self.assertEqual(columns.shape, (N * N * M, 2))
        self.assertGreater(np.linalg.norm(columns[:, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
