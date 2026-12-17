import unittest
from unittest import mock

import numpy as np

import bressloff_angular_krylov as reference
import bressloff_spatial_verify as study


class SpatialVerificationTests(unittest.TestCase):
    @staticmethod
    def data(n):
        x = np.arange(n)[:, None, None]
        y = np.arange(n)[None, :, None]
        k = np.arange(96)[None, None, :]
        field = (0.08 + 0.006 * np.cos(2 * np.pi * x / n)
                 + 0.004 * np.sin(4 * np.pi * y / n)
                 + 0.002 * np.cos(2 * np.pi * (x + y) / n)
                 + 0.001 * np.sin(2 * np.pi * k / 96))
        rng = np.random.default_rng(1200 + n)
        vector = rng.normal(size=(n, n, 96))
        vector += 0.15 * np.cos(2 * np.pi * (x + 2 * y + k) / n)
        return np.asarray(field, dtype=np.float64), np.asarray(vector, dtype=np.float64)

    def test_matches_original_on_odd_widths_and_orders(self):
        for n, order in ((7, 17), (9, 31)):
            field, vector = self.data(n)
            expected = reference.verify_vector(field, vector, -0.02, order=order)
            actual = study.verify_vector(field, vector, -0.02, order=order)
            self.assertEqual(set(actual), {"physical_residual", "metric_residual", "metric_quotient"})
            np.testing.assert_allclose(actual["physical_residual"], expected["physical_residual"], rtol=2e-11, atol=2e-12)
            np.testing.assert_allclose(actual["metric_residual"], expected["metric_residual"], rtol=2e-11, atol=2e-12)
            np.testing.assert_allclose(actual["metric_quotient"], expected["metric_quotient"], rtol=2e-11, atol=2e-12)

    def test_guard_runs_at_orientation_and_tile_boundaries(self):
        field, vector = self.data(7)
        calls = []
        result = study.verify_vector(field, vector, 0.01, order=13, guard=lambda: calls.append(1))
        self.assertTrue(np.isfinite(result["physical_residual"]))
        self.assertGreaterEqual(len(calls), 2 * 96 + 2 * ((7 + study.DIAGONAL_BATCH - 1) // study.DIAGONAL_BATCH))

    def test_rejects_nonfinite_inputs_and_invalid_controls(self):
        field, vector = self.data(7)
        with self.assertRaises(ValueError):
            study.verify_vector(field, vector, np.nan, order=13)
        with self.assertRaises(ValueError):
            study.verify_vector(field, vector, 0.0, order=0)
        bad = vector.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            study.verify_vector(field, bad, 0.0, order=13)
        with self.assertRaises(TypeError):
            study.verify_vector(field, vector, 0.0, order=13, guard=object())

    def test_budget_is_below_release_limit(self):
        budget = study.memory_budget()
        self.assertLess(budget["bound_bytes"], int(1.65 * 2**30))
        self.assertEqual(budget["batch_coordinates"], study.DIAGONAL_BATCH)

    def test_wider_quadrature_is_created_once_per_verification(self):
        field, vector = self.data(7)
        original = study.wider.c.roots_legendre
        with mock.patch.object(study.wider.c, "roots_legendre", wraps=original) as roots:
            study.verify_vector(field, vector, -0.02, order=13)
        self.assertEqual(roots.call_count, 1)

    def test_exact_zero_remainder_is_valid(self):
        field, vector = self.data(7)
        with mock.patch.object(
                study, "_action_from_band",
                side_effect=lambda band, coeff, diagonal, guard: 0.25 * coeff.astype(np.complex128)):
            result = study.verify_vector(field, vector, 0.25, order=13)
        self.assertEqual(result["physical_residual"], 0.0)
        self.assertEqual(result["metric_residual"], 0.0)


if __name__ == "__main__":
    unittest.main()
