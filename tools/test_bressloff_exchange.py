import json
from pathlib import Path
import unittest

import numpy as np
from scipy.special import expit

from bressloff_exchange import Roll, coefficients, response
from bressloff_emergence import build


class ExchangeTest(unittest.TestCase):
    def test_logistic_is_centered_and_slope_normalized(self):
        x = np.linspace(-2., 2., 51)
        for b in (-.15, 0., .1):
            zeta = np.arctanh(b)
            p = expit(-2*zeta)
            f, df = response(x, b)
            y = expit(2*(x-zeta))
            np.testing.assert_allclose(f, (y-p)/(2*p*(1-p)), atol=1e-14)
            np.testing.assert_allclose(df, y*(1-y)/(p*(1-p)))

    def test_near_onset_centered_limit(self):
        r = Roll("even", 13, 24)
        row = r.evaluate(0., 1e-6)
        self.assertAlmostEqual(row["transverse_rate"]/1e-6, row["cubic_rate"]/1e-6, delta=.0001)
        self.assertGreater(row["transverse_rate"], 0.)
        self.assertLess(row["other_rate"], 0.)
        self.assertLess(abs(row["translation_rate"]), 1e-10)
        self.assertLess(row["residual"], 1e-12)

    def test_triad_splitting_and_bias_reversal(self):
        r = Roll("even", 13, 24)
        a = r.evaluate(.01, 1e-6)
        b = r.evaluate(-.01, 1e-6)
        self.assertGreater(a["transverse_rate"], 0.)
        self.assertAlmostEqual(a["transverse_rate"], b["transverse_rate"], delta=1e-11)
        self.assertAlmostEqual(a["transverse_rate"]/a["cubic_rate"], 1., delta=.002)

    def test_noncontoured_exchange(self):
        r = Roll("bulk", 13, 24)
        self.assertGreater(r.evaluate(.01, .0003)["transverse_rate"], 0.)
        self.assertLess(r.evaluate(.01, .0005)["transverse_rate"], 0.)

    def test_quadratic_feedback_against_full_field(self):
        r = Roll("even", 13, 24)
        c = coefficients("even", 24)
        self.assertAlmostEqual(r.d, c["gap_constant"], places=9)
        self.assertLess(c["gap_bias_squared"], 0.)
        b, e = .1, 1e-6
        row = r.evaluate(b, e)
        # Mean rate removes the O(sqrt(excess)) resonant splitting.
        center = (row["transverse_rate"]+row["paired_rate"])/2
        d = c["gap_constant"]+b*b*c["gap_bias_squared"]
        a = c["self_constant"]+b*b*c["self_bias_squared"]
        self.assertAlmostEqual(center/e, -d/a, delta=.0001)
        self.assertAlmostEqual(row["amplitude"]**2/e, 1/a, delta=.0001)

    def test_smaller_rate_crosses_without_stabilizing(self):
        r = Roll("even", 17, 24)
        before = r.evaluate(.01, .0001)
        after = r.evaluate(.01, .001)
        self.assertLess(before["paired_rate"], 0.)
        self.assertGreater(after["paired_rate"], 0.)
        self.assertGreater(min(before["transverse_rate"], after["transverse_rate"]), 0.)

    def test_centered_degeneracy(self):
        row = Roll("even", 17, 24).evaluate(0., .0001)
        self.assertAlmostEqual(row["paired_rate"], row["transverse_rate"], places=10)

    def test_scalar_full_jacobian(self):
        # Direct 2D real-space finite differences bypass the block factorization.
        n = 9
        r = Roll("bulk", n, 24)
        b, e = .01, .0003
        gain = r.c["critical_mu"]*(1+e)
        z, _, _ = r.solve(gain, b, np.sqrt(e))
        local, diag = build(r.c)

        def rhs(x):
            f = response(x, b)[0]
            return -x+gain*(local[0, 0]*f+np.fft.irfft2(np.fft.rfft2(f)*diag[..., 0], s=x.shape))

        h = 1e-6
        jac = np.stack([((rhs(z+d)-rhs(z-d))/(2*h)).ravel()
                        for d in (h*np.eye(n*n)).reshape(-1, n, n)], axis=1)
        values = np.sort(np.linalg.eigvals(jac).real)[::-1]
        row = r.evaluate(b, e)
        expected = [row["transverse_rate"]]*2+[row["translation_rate"]]
        np.testing.assert_allclose(values[:3], expected, atol=1e-9)

    def test_require_supercritical_roll(self):
        with self.assertRaises(ValueError):
            Roll("bulk", 13, 24).evaluate(.1, .0001)

    def test_saved_grid_and_crossings(self):
        path = Path(__file__).resolve().parents[1]/"reports/bressloff-exchange.json"
        data = json.loads(path.read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(len(data["alternatives"]), 18)
        for case in data["alternatives"]:
            self.assertLess(max(case["gap_constant"], case["gap_bias_squared"]), 0.)
        rows = [r for r in data["rows"] if r["kind"] == "even"]
        self.assertEqual(len(rows), 72)
        self.assertGreater(min(r["transverse_rate"] for r in rows), 0.)
        self.assertEqual(len(data["crossings"]), 6)
        for row in data["crossings"]:
            scalar = row["kind"] == "bulk"
            self.assertLess(abs(row["transverse_rate" if scalar else "paired_rate"]), 1e-10)
            self.assertGreater(-row["paired_rate"] if scalar else row["transverse_rate"], 1e-6)


if __name__ == "__main__":
    unittest.main()
