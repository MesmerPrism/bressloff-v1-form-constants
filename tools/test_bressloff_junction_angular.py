import unittest

import numpy as np

from bressloff_junction_angular import (
    centered_fourier_parity, physical_parity, require_genuine,
)


class JunctionAngularChecks(unittest.TestCase):
    def test_rejects_trivial_small_state_even_with_small_residual(self):
        with self.assertRaises(ValueError):
            require_genuine({"x": 1e-20, "y": 1e-20, "z": 1e-20, "ratio": 1.0, "product": 1e-60})

    def test_rejects_negative_product(self):
        with self.assertRaises(ValueError):
            require_genuine({"x": .012, "y": .012, "z": -.012, "ratio": 1.0, "product": -1e-6})

    def test_rejects_ratio_error(self):
        with self.assertRaises(ValueError):
            require_genuine({"x": .012, "y": .012, "z": .012, "ratio": 1.00001, "product": 1e-6})

    def test_physical_and_centered_parity_are_separate_checks(self):
        u = np.zeros((5, 5, 8))
        u[1, 2, 3] = 1.0
        self.assertGreater(physical_parity(u), 0.0)
        self.assertGreaterEqual(centered_fourier_parity(u), 0.0)

    def test_centered_fourier_check_uses_reversal_without_conjugation(self):
        rng = np.random.default_rng(7)
        u = rng.normal(size=(5, 5, 8))
        coeff = np.fft.fftshift(np.fft.fftn(u, axes=(0, 1), norm="ortho"), axes=(0, 1))
        expected = np.linalg.norm(coeff - coeff[::-1, ::-1, :]) / np.linalg.norm(coeff)
        self.assertAlmostEqual(centered_fourier_parity(u), expected)


if __name__ == "__main__":
    unittest.main()
