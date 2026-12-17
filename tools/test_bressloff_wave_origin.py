import unittest

import numpy as np

import bressloff_wave_origin as wo


class WaveOriginPrimitiveTests(unittest.TestCase):
    def test_exact_pointwise_split_recombines_without_series_truncation(self):
        u = np.array([-0.7, -0.11, 0.0, 0.23, 0.81], dtype=float)
        bias = 0.01
        parts = wo.split_response(u, bias)
        self.assertTrue(np.allclose(wo.recombine_response(parts), wo.exact_response(u, bias), atol=1e-15))
        self.assertTrue(np.allclose(parts[0], u, atol=1e-15))
        self.assertTrue(np.allclose(parts[1], bias * u * u, atol=1e-15))

    def test_resonant_pair_is_exactly_separated_from_other_quadratic_pairs(self):
        n = 9
        u_hat = np.zeros((n, n, 4), dtype=complex)
        u_hat[0, 1, 0] = 0.3 + 0.2j
        u_hat[-1, -1, 0] = -0.4 + 0.1j
        u_hat[2, 0, 1] = 0.7 - 0.2j
        quadratic5 = np.array([0.25 + 0.1j, 0.0, 0.0, 0.0])
        pair, remainder = wo.split_quadratic_from_oversampled(quadratic5, u_hat, 0.01)
        expected = 2 * 0.01 * np.conj(u_hat[0, 1] * u_hat[-1, -1])
        self.assertTrue(np.allclose(pair, expected, atol=1e-15))
        self.assertTrue(np.allclose(pair + remainder, quadratic5, atol=1e-15))

    def test_operator_uses_mu_not_excess(self):
        ov = wo._backend()
        h = ov.b.Hexagon("even", 45, 48)
        self.assertAlmostEqual(wo.operator_mu(h), h.c["critical_mu"] * 1.06, places=14)

    def test_complex_forcing_recombination_and_signed_projection(self):
        a = np.zeros(48, dtype=complex)
        b = np.zeros(48, dtype=complex)
        a[:4] = (1.0 + 2.0j, -0.5 + 0.25j, 0.1 - 0.3j, 0.7 + 0.0j)
        b[:4] = (-0.2 + 0.1j, 0.3 - 0.4j, 0.2 + 0.0j, -0.1 + 0.2j)
        total = a + b
        self.assertLess(np.max(np.abs(wo._forcing(a) + wo._forcing(b) - wo._forcing(total))), 1e-14)
        self.assertAlmostEqual(wo.signed_projection(a, total),
                               float(np.vdot(a, total).real / np.vdot(total, total).real), places=14)
        self.assertAlmostEqual(wo.signed_projection(a, total) + wo.signed_projection(b, total), 1.0, places=14)

    def test_yz_projection_uses_nonzero_critical_angular_vectors(self):
        w = np.zeros((3, 48), dtype=float)
        w[1, 3] = 2.0
        w[2, 3] = 2.0
        coeff = np.zeros(48, dtype=complex)
        coeff[3] = 1.5
        coeff[3] = 1.5 - 0.75j
        pair = wo.yz_pair_from_critical(w, coeff, coeff, 0.01)
        self.assertGreater(np.linalg.norm(pair), 0.0)
        self.assertNotAlmostEqual(pair[3].real, 0.0, places=14)

    def test_oversampled_quadratic_has_no_base_grid_alias(self):
        modes = np.zeros((45, 45, 1), dtype=complex)
        modes[-22, 0, 0] = 1.0
        padded_quadratic = np.array([0.25 + 0.0j])
        pair, remaining = wo.split_quadratic_from_oversampled(padded_quadratic, modes, 0.01)
        self.assertAlmostEqual(abs(pair[0]), 0.0, places=14)
        self.assertAlmostEqual(abs(remaining[0] - 0.25), 0.0, places=14)

    def test_complex_k2_metrics_are_two_sided(self):
        angles = np.arange(48)
        pure_plus = np.exp(2j * np.pi * 2 * angles / 48)
        pure_minus = np.exp(-2j * np.pi * 2 * angles / 48)
        cosine = np.cos(2 * np.pi * 2 * angles / 48)
        unrelated = (3.0 + 2.0 * np.exp(2j * np.pi * angles / 48) +
                     np.exp(2j * np.pi * 7 * angles / 48) + 0.5 * (-1.0) ** angles)
        self.assertAlmostEqual(wo.angular_k2_fraction(pure_plus), 1.0, places=14)
        self.assertAlmostEqual(wo.angular_k2_fraction(pure_minus), 1.0, places=14)
        self.assertAlmostEqual(wo.angular_k2_fraction(cosine), 1.0, places=14)
        self.assertAlmostEqual(wo.angular_k2_fraction(unrelated), 0.0, places=14)

    def test_signed_complex_k2_projection_uses_both_bins(self):
        angles = np.arange(48)
        total = np.cos(2 * np.pi * 2 * angles / 48)
        part = 2.0 * total
        unrelated = np.exp(2j * np.pi * 5 * angles / 48)
        self.assertAlmostEqual(wo.signed_angular_k2_projection(part, total), 2.0, places=14)
        self.assertAlmostEqual(wo.signed_angular_k2_projection(unrelated, total), 0.0, places=14)


if __name__ == "__main__":
    unittest.main()
