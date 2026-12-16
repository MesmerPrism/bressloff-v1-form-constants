import importlib.util
import unittest
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("exchange_refinement", HERE / "bressloff_exchange_refinement.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class ExchangeRefinementTests(unittest.TestCase):
    def test_exchange_is_involution_and_uses_mixed_spatial_index(self):
        n, m = 5, 6
        u = np.arange(n * n * m, dtype=float).reshape(n, n, m)
        exchanged = mod.exchange_physical(u)
        assert np.array_equal(mod.exchange_physical(exchanged), u)
        assert exchanged[1, 2, 3] == u[1, (-1 - 2) % n, (-3) % m]


    def test_centered_fourier_padding_preserves_constant_field(self):
        u = np.ones((5, 5, 2))
        padded = mod.centered_fourier_pad(u, 9)
        assert padded.shape == (9, 9, 2)
        assert np.max(np.abs(padded - 1.0)) < 1e-12


    def test_normalized_residuals_are_scale_invariant_and_zero_for_symmetric_data(self):
        u = np.zeros((5, 5, 2))
        u[1, 2, 0] = 1.0
        u[4, 3, 0] = 1.0
        metrics = mod.exchange_metrics(u, u, lambda v: v)
        assert metrics["field_exchange_residual"] == 0.0
        assert metrics["commutator_residual"] == 0.0


    def test_exchange_metric_labels_match_requested_sign_convention(self):
        u = np.zeros((5, 5, 2))
        u[1, 2, 0] = 1.0
        u[1, 2, 1] = -1.0
        metrics = mod.exchange_metrics(u, u, lambda v: v)
        assert metrics["vector_even_residual"] == 0.0
        assert metrics["vector_odd_residual"] > 1.0


    def test_exchange_metrics_uses_field_argument_separately_from_vector(self):
        field = np.zeros((5, 5, 2))
        field[1, 1, 0] = 1.0
        vector = np.ones((5, 5, 2))
        metrics = mod.exchange_metrics(field, vector, lambda v: v)
        assert metrics["field_exchange_residual"] > 0.0
        assert metrics["vector_even_residual"] == 0.0
        assert "commutator_direct_residual" not in metrics

    def test_xyz_normalization(self):
        for factor in (0.03, 1, 8):
            normalized = mod.normalized_xyz(factor * np.array([3j, 0, -4]))
            np.testing.assert_allclose(normalized, [0.6, 0, 0.8])
        with self.assertRaises(ValueError):
            mod.normalized_xyz(np.zeros(3))

    def test_unprojected_rate_check(self):
        with self.assertRaises(ArithmeticError):
            mod.physical_residual(np.ones(3), np.array([1.0, 1.0, 1.00001]), 1.0)
