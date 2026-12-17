import unittest

import numpy as np

from bressloff_branch_angular import angular_hexagon
from bressloff_midpoint_interval import bound_response_slopes
from bressloff_midpoint_tube import lift_block
from bressloff_oversample import Padded, b


def inversion(value):
    index = (-np.arange(value.shape[0])) % value.shape[0]
    return value[np.ix_(index, index)]


class MidpointIntervalRealPaddedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = angular_hexagon(5, 72)
        cls.a = Padded(cls.h, 15, .01032)
        rng = np.random.default_rng(125)
        raw = .08 * rng.standard_normal((5, 5, 5, 5))
        cls.coeffs = np.asarray([.5 * (v + inversion(v)) for v in raw])

    def test_partial_lift_uneven_blocks_enclose_real_response_slopes(self):
        smin, upper, diagnostics = bound_response_slopes(
            self.a, self.coeffs, -.7, .8, block_size=3)
        self.assertGreater(smin, 0.0)
        self.assertTrue(np.isfinite(upper).all())
        self.assertGreaterEqual(diagnostics["nonrigorous_outward_allowance"], 0.0)
        self.assertEqual(diagnostics["blocks"], 2)

        observed = []
        for t in np.linspace(-.7, .8, 41):
            field = sum(self.coeffs[k] * t**k for k in range(5))
            lifted = lift_block(self.h, field, 0, self.coeffs.shape[3])
            observed.append(b.response(lifted, self.h.bias)[1])
        observed = np.asarray(observed)
        self.assertGreaterEqual(float(observed.min()), smin - 1e-12)
        self.assertTrue(np.all(observed <= upper[None, ...] + 1e-12))
        self.assertTrue(np.all(upper == inversion(upper)))
        cap = 1.0 / (1.0 - self.h.bias**2)
        self.assertLessEqual(float(upper.max()), cap)

    def test_rejects_negative_or_nonfinite_allowance(self):
        for value in [-1, np.nan, np.inf]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                bound_response_slopes(self.a, self.coeffs, -.7, .8, allowance=value)

    def test_rejects_complex_coefficients(self):
        with self.assertRaises(ValueError):
            bound_response_slopes(self.a, self.coeffs + 1j, -.7, .8)

    def test_rejects_odd_coefficient(self):
        odd = self.coeffs.copy()
        odd[2, 1, 0, 0] += 1e-4
        with self.assertRaises(ValueError):
            bound_response_slopes(self.a, odd, -.7, .8, block_size=3)

    def test_inside_peak_and_negative_bias_are_not_endpoint_only(self):
        class Fake:
            h = type("H", (), {"n": 3, "m": 1, "bias": -.2,
                                 "c": {"critical_mu": 1.0}})()
            p = 9
            def lift(self, value):
                return np.tile(value, (3, 3, 1))

        coeffs = np.zeros((5, 3, 3, 1))
        coeffs[0] = np.arctanh(-.2)
        coeffs[2] = .25
        smin, upper, _ = bound_response_slopes(Fake(), coeffs, -1.0, 1.0)
        peak = 1.0 / (1.0 - .2**2)
        self.assertLessEqual(smin, peak)
        self.assertEqual(float(upper.max()), peak)


if __name__ == "__main__":
    unittest.main()
