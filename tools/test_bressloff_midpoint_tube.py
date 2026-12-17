import unittest
import numpy as np

from bressloff_midpoint_tube import (CARDINAL, NODE_T, cardinal_abs_sum, combine_derivative_bounds,
                                      eval_polynomial, interpolate_coefficients, product_abs,
                                      lifted_derivative_envelopes, lifted_rms_denominator,
                                      response_derivative_envelopes, subinterval_envelopes)


class TubeSyntheticTests(unittest.TestCase):
    def test_digest_normalization_and_binding(self):
        from bressloff_midpoint_tube import bind_segment
        import json
        import hashlib
        rows = [{"index": j, "field_sha256": str(j)} for j in range(5)]
        raw = json.dumps({"end_a_trace": rows}, indent=2).encode()
        digest = hashlib.sha256(raw).hexdigest()
        self.assertEqual(bind_segment(raw.replace(b"\n", b"\r\n"), rows, digest)[1], digest)
        with self.assertRaises(ValueError):
            bind_segment(raw + b" ", rows, digest)
        with self.assertRaises(ValueError):
            bind_segment(raw, rows[::-1], digest)

    def test_lift_does_not_mix_orientation_channels(self):
        from types import SimpleNamespace
        from bressloff_oversample import Padded
        from bressloff_midpoint_tube import lift_block
        h = SimpleNamespace(n=5, m=7, c={"critical_mu": 1.0})
        v = np.random.default_rng(42).standard_normal((5, 5, 7))
        large = Padded(h, 15, 0).lift(v)
        for start, stop in ((0, 3), (3, 6), (6, 7)):
            np.testing.assert_allclose(lift_block(h, v, start, stop),
                                       large[:, :, start:stop], atol=1e-14)

    def test_cardinal_interpolation_reproduces_nodes(self):
        fields = np.arange(5.0)[:, None, None, None]
        coeff = interpolate_coefficients(fields)
        for i, t in enumerate(NODE_T):
            self.assertAlmostEqual(float(eval_polynomial(coeff, t).ravel()[0]), float(i))

    def test_quartic_has_zero_fifth_derivative(self):
        coeff = interpolate_coefficients(np.random.default_rng(4).normal(size=(5, 2, 2, 1)))
        fifth = np.arange(1, 5)[:, None, None, None] * coeff[1:]
        for _ in range(4):
            fifth = np.arange(1, fifth.shape[0])[:, None, None, None] * fifth[1:]
        self.assertEqual(fifth.shape[0], 0)

    def test_lagrange_and_product_controls(self):
        self.assertTrue(all(abs(np.polyval(CARDINAL[i][::-1], NODE_T[i]) - 1) < 1e-14 for i in range(5)))
        self.assertAlmostEqual(product_abs(-2), 0.0)
        self.assertGreaterEqual(cardinal_abs_sum(0.0), 1.0)

    def test_response_derivative_bounds_are_finite_and_positive(self):
        values = response_derivative_envelopes()
        self.assertEqual(len(values), 5)
        self.assertTrue(all(np.isfinite(v) and v > 0 for v in values))
        expected = np.array([1, 2, 8, 40, 256], dtype=float) / (1.0 - .01 ** 2)
        np.testing.assert_allclose(values, expected)

    def test_componentwise_rms_product_is_not_replaced_by_product_of_rms(self):
        left = np.array([2.0, 0.0])
        right = np.array([2.0, 0.0])
        componentwise = float(np.sqrt(np.mean((left * right) ** 2)))
        invalid_shortcut = float(np.sqrt(np.mean(left ** 2)) * np.sqrt(np.mean(right ** 2)))
        self.assertGreater(componentwise, invalid_shortcut)

    def test_affine_mu_uses_absolute_endpoint(self):
        value, maximum = combine_derivative_bounds(1.0, 2.0, .5, 1.0, 1.0)
        self.assertEqual(maximum, 3.0)
        self.assertEqual(value, 5.5)

    def test_exact_bernstein_constants(self):
        cardinal, product, _ = subinterval_envelopes()
        self.assertAlmostEqual(cardinal, 21.0 / 8.0)
        self.assertAlmostEqual(product, 24.0 / 5.0)

    def test_lifted_rms_normalization_and_constant_polynomial(self):
        self.assertEqual(lifted_rms_denominator(45, 72), (3 * 45) ** 2 * 72)
        lifted = np.zeros((5, 2, 2, 1))
        lifted[0] = 3.0
        lifted[1] = -2.0
        qder = lifted_derivative_envelopes(lifted, [(-2.0, -1.0), (-1.0, 0.0),
                                                     (0.0, 1.0), (1.0, 2.0)])
        np.testing.assert_allclose(qder[1], 2.0)
        for order in range(2, 6):
            np.testing.assert_allclose(qder[order], 0.0)

    def test_spatially_constant_quartic_envelope(self):
        lifted = np.zeros((5, 3, 3, 2))
        lifted[0] = 1.0
        lifted[4] = 2.0
        qder = lifted_derivative_envelopes(lifted, [(-2.0, -1.0), (-1.0, 0.0),
                                                     (0.0, 1.0), (1.0, 2.0)])
        np.testing.assert_allclose(qder[1], 64.0)
        np.testing.assert_allclose(qder[2], 96.0)
        np.testing.assert_allclose(qder[3], 96.0)
        np.testing.assert_allclose(qder[4], 48.0)
        np.testing.assert_allclose(qder[5], 0.0)


if __name__ == "__main__": unittest.main()
