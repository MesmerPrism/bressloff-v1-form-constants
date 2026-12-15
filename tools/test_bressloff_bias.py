import json
from pathlib import Path
import unittest

import numpy as np

from bressloff_bias import compare, sheet, solve
from bressloff_exchange import Roll, response
from bressloff_hexagon import Hexagon


ROOT = Path(__file__).resolve().parents[1]


class BiasTest(unittest.TestCase):
    def test_logistic_parameter_invariance(self):
        x = np.arange(-3, 4)/5.
        for gamma in (.5, 2., 4.):
            b = .03
            zeta = 2*np.arctanh(b)/gamma
            a = 2*x/gamma
            p = 1/(1+np.exp(gamma*zeta))
            normalized = (1/(1+np.exp(-gamma*(a-zeta)))-p)/(2*p*(1-p))
            f, df = response(x, b)
            reverse, dr = response(-x, -b)
            np.testing.assert_allclose(f, normalized, atol=1e-14)
            np.testing.assert_allclose(f, -reverse)
            np.testing.assert_allclose(df, dr)

    def test_independent_normalization_matches_previous_unequal_branch(self):
        old = json.loads((ROOT/"reports/bressloff-rectangle.json").read_bytes())
        h = Hexagon("even", 17, 24)
        for r in (.25, .5):
            z, e, _ = solve(h, r)
            reference = next(x for x in old["rows"] if x["kind"] == "even"
                             and x["n"] == 17 and x["ratio"] == r)
            self.assertAlmostEqual(e, reference["excess"], delta=1e-9)
            amps = h.waves.real@z.ravel()/z.size
            np.testing.assert_allclose(amps, reference["amplitudes"], atol=1e-8)
            err = h.c["critical_mu"]*(1+e)*h.apply(response(z, h.bias)[0])-z
            self.assertLess(abs(err).max(), 1e-12)

    def test_must_compare_with_same_kernel(self):
        h = Hexagon("even", 13, 24, kernel="wrapped")
        with self.assertRaises(ValueError):
            compare(h, Roll("even", 13, 24), .25)

    def test_small_bias_changes_shape_rate_sign(self):
        roll = Roll("even", 13, 24)
        rates = [compare(Hexagon("even", 13, 24, bias=b), roll, .5)
                 for b in (.001, .01)]
        self.assertGreater(rates[0]["leading_rate"], 0.)
        self.assertLess(rates[1]["leading_rate"], 0.)
        self.assertGreater(min(r["roll_rate"] for r in rates), 0.)

    def test_exact_zero_control(self):
        h = sheet(13, 24, "finite", 0.)
        self.assertEqual(h.eta, 0.)
        self.assertEqual(h.cubic(.0001)["phase"], 0.)
        z, e, _ = solve(h, .25)
        err = h.c["critical_mu"]*(1+e)*h.apply(np.tanh(z))-z
        self.assertLess(abs(err).max(), 1e-12)
        for invalid in (-.001, np.nan, .2):
            with self.assertRaises(ValueError):
                sheet(13, 24, "finite", invalid)

    def test_saved_grid_pairs_and_sign_brackets(self):
        data = json.loads((ROOT/"reports/bressloff-bias.json").read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(len(data["rows"]), 72)
        self.assertEqual(len(data["crossings"]), 16)
        index = {(r["kernel"], r["ratio"], r["m"], r["bias"]): r for r in data["rows"]}
        self.assertEqual(len(index), 72)
        for (kernel, ratio, m, b), row in index.items():
            other = index[kernel, ratio, 72-m, b]
            for key in ("leading_rate", "hexagon_rate", "roll_rate"):
                self.assertEqual(row[key] < 0., other[key] < 0.)
            self.assertGreater(row["roll_rate"], 0.)
            self.assertLess(row["residual"], 1e-12)
            x, y, z = row["amplitudes"]
            self.assertAlmostEqual(x/((y+z)/2), ratio, delta=1e-9)
            if b in (0., .01, .1):
                self.assertEqual(row["leading_rate"] < 0., b > 0.)
        for cross in data["crossings"]:
            key = cross["kernel"], cross["ratio"], cross["m"]
            rates = [index[key+(b,)][cross["rate"]] for b in cross["bracket"]]
            self.assertEqual(rates, cross["rates"])
            self.assertLess(rates[0]*rates[1], 0.)
            self.assertEqual(rates[0] > 0., cross["rate"] == "leading_rate")


if __name__ == "__main__":
    unittest.main()
