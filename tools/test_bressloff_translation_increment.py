import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_translation_increment as inc


class TranslationIncrementTests(unittest.TestCase):
    def test_factors_and_signs(self):
        constants = {key: 0.0 for key in inc.CONSTANTS}
        constants.update(k=2.0, g=3.0, e0=0.3, e1=0.2, w=0.4,
                        l1=0.5, l2=0.6, l3=0.7, tau=0.01)
        got = inc.bound(0.1, 0.2, constants, additive=0.0)
        self.assertTrue(math.isclose(got["x"], 0.3 / 3.0))
        self.assertTrue(math.isclose(
            got["gamma"], 3.0 - 0.02 - 0.2 * 0.5 - 0.2**2 * 0.6 / 2 - 0.2**3 * 0.7 / 6))
        self.assertLess(got["second_coeff_lower"], 2.0)
        self.assertGreater(got["residual_over_r_upper"], 0.0)

    def test_exact_low_dimensional_varying_schur_both_signs(self):
        # H_s(r)=[[d_s(r), B(r)],[B(r), C(r)]] is real symmetric with
        # nonzero B0, nonvanishing directional B1, varying positive C, and
        # an intentionally approximate W with a weak E1 defect.
        b0, b1, c0 = 0.02, 0.03, 2.0
        w = 0.04
        weak_e1 = abs(b1 - c0 * w)
        self.assertNotEqual(b0, 0.0)
        self.assertNotEqual(b1, 0.0)
        self.assertNotEqual(w, 0.0)
        self.assertGreater(weak_e1, 0.0)

        def entries(sign, radius):
            d = sign * 0.8 * radius + 1.5 * radius * radius
            B = b0 + b1 * radius + 0.4 * radius * radius
            C = c0 + 0.5 * radius
            return d, B, C

        def schur(sign, radius):
            d, B, C = entries(sign, radius)
            return d - B * B / C

        # The exact displaced Schur cancellation uses the displaced C(r):
        # [1,x]H[1,x] - (B+C*x)^2/C = d-B^2/C for any fixed x.
        x = -b0 / c0
        for sign in (-1.0, 1.0):
            increments = []
            for radius in (0.005, 0.01, 0.02):
                d, B, C = entries(sign, radius)
                trial = d + 2.0 * x * B + x * x * C
                residual_penalty = (B + C * x) ** 2 / C
                cancelled = trial - residual_penalty
                direct = schur(sign, radius) - schur(sign, 0.0)
                self.assertTrue(math.isclose(cancelled - schur(sign, 0.0), direct,
                                              rel_tol=0.0, abs_tol=1e-14))
                increments.append(direct)
            if sign < 0:
                self.assertTrue(all(value < 0.0 for value in increments))
            else:
                self.assertTrue(all(value > 0.0 for value in increments))

    def test_rejects_bad_range(self):
        with self.assertRaises(ValueError):
            inc.bound(0.0, 1.0, {key: 1.0 for key in inc.CONSTANTS})

    def test_angular_clearance(self):
        got = inc.angular_clearance()
        self.assertTrue(math.isclose(got["minimum_abs_clearance"], 0.03601757392636884,
                                     rel_tol=0.0, abs_tol=1e-14))
        self.assertTrue(math.isclose(got["residual_clearance"], 0.03597209515047325,
                                     rel_tol=0.0, abs_tol=1e-14))
        self.assertLess(got["angular_window_upper"], math.pi)


if __name__ == "__main__":
    unittest.main()
