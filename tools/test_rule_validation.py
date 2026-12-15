import unittest

import numpy as np

from rule_validation import SCALE, tangent, residual, shoot_pair
from rule_validation_fields import analyze, integrate_fields
from rule_validation_hex import coefficients


class ValidationTest(unittest.TestCase):
    def test_gaussian_width_units(self):
        for sigma in (2., 5.):
            x = np.arange(-3 * sigma, 3 * sigma + 1.)
            w = np.exp(-(x / sigma) ** 2)
            for mode in (0., 0.9, 1.8):
                gain = np.cos(2 * np.pi * mode * x / 32.) @ w / w.sum()
                expected = np.exp(-(SCALE * mode * (sigma / 2.)) ** 2 / 4.)
                self.assertAlmostEqual(gain, expected, delta=3e-5)

    def test_tangent_and_partial_derivative(self):
        z = tangent(55., -1, 0., [0.18, 0.18, 0.4, 0.52])
        self.assertLess(max(abs(residual(z, 55., -1, 0.))), 1e-7)
        dx = np.array([0., 0., 0., 0.001])
        a = residual(z - dx, 55., -1, 0.)[2]
        b = residual(z + dx, 55., -1, 0.)[2]
        self.assertGreater(min(a, b), 0.)
        self.assertLess(abs(a - b) / 0.002, 2e-4)

    def test_pair_symmetry_and_antisymmetric_mode(self):
        row = shoot_pair(65.)
        self.assertLess(row["symmetric_closure"], 1e-8)
        self.assertGreater(row["antisymmetric_radius"], 1.)
        self.assertGreater(row["depth"], 0.01)
        self.assertEqual(row["response_periods"], 2)

    def test_temporal_reversal_and_uniform_guard(self):
        x = np.arange(100)
        values = np.cos(2. * np.pi * 4 * x / len(x))
        y = np.repeat([values, -values, values, -values], 16, axis=0)
        stats = analyze(y, 16)
        self.assertAlmostEqual(stats["corr_t"], -1.)
        self.assertAlmostEqual(stats["corr_2t"], 1.)
        self.assertEqual(stats["dominant_cycles"], 4)
        self.assertIsNone(analyze(0. * y, 16)["corr_t"])

    def test_coupling_leaves_identical_fields_unchanged(self):
        fields = integrate_fields([55.] * 2, [.8] * 2, [1, 1], 8, 2, 64, 4,
                                  coupling=0.02)
        np.testing.assert_array_equal(fields[0], fields[1])

    def test_hexagonal_jet_convergence_and_symmetry(self):
        minus = coefficients(55., -1, 7)
        plus = coefficients(110., 1, 7)
        refined = coefficients(110., 1, 9)
        self.assertEqual(minus["a"], 0.)
        self.assertGreater(abs(plus["a"]), 1e-3)
        for key in ("a", "b", "c"):
            self.assertAlmostEqual(plus[key], refined[key], delta=1e-6)
        for row in (minus, plus):
            self.assertLess(row["critical_multiplier_error"], 1e-7)
            self.assertLess(row["quadratic_residual"], 1e-7)
            self.assertLess(row["cubic_difference_check"], 0.02)


if __name__ == "__main__":
    unittest.main()
