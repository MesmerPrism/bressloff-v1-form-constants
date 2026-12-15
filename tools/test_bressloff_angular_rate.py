import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_angular_rate as rate


class AngularRateTests(unittest.TestCase):
    def test_derivative_and_blocked_report(self):
        n = 9
        x = np.arange(n)[:, None, None]
        y = np.arange(n)[None, :, None]
        field = np.zeros((n, n, 96))
        field[..., 0] = np.sin(2 * np.pi * x[..., 0] / n)
        field[..., 1] = np.cos(2 * np.pi * y[..., 0] / n)
        dx = rate.derivative(field, 0)
        self.assertLess(float(np.max(np.abs(dx.imag))), 1e-12)
        self.assertAlmostEqual(float(np.mean(dx.real[..., 0] ** 2)), 0.5, places=5)
        with tempfile.TemporaryDirectory() as temp:
            data = rate.report(temp)
        self.assertEqual(data["status"], "blocked_missing_atomic_96_input")
        self.assertFalse(data["eigenvalue_claim"])

    def test_streamed_operator_small_grid(self):
        n = 9
        field = np.zeros((n, n, 96), dtype=float)
        field[..., 0] = 0.02 * np.cos(2 * np.pi * np.arange(n)[:, None] / n)
        operator = rate.StreamedOperator(field, order=32)
        value = np.zeros_like(field, dtype=complex)
        value[..., 0] = 0.01 * np.sin(2 * np.pi * np.arange(n)[:, None] / n)
        image = operator.apply(value)
        self.assertEqual(image.shape, value.shape)
        self.assertTrue(np.isfinite(image).all())
        self.assertLess(float(np.linalg.norm(image.ravel())), 1.0)


if __name__ == "__main__":
    unittest.main()
