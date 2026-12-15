import json
from pathlib import Path
import unittest

import numpy as np

from bressloff_hexagon import Hexagon


class HexagonTest(unittest.TestCase):
    def test_equal_mode_cubic_jacobian(self):
        h = Hexagon("even", 13, 24)
        c = h.cubic(.0001)
        r = c["cubic_amplitude"]

        def action(x):
            z = x[:3]+1j*x[3:]
            powers = np.abs(z)**2
            dz = z*(.0001-h.a*powers-(h.a+h.d)*(powers.sum()-powers))
            dz += h.eta*np.conj(np.roll(z, 1)*np.roll(z, -1))
            return np.r_[dz.real, dz.imag]

        x = np.r_[r, r, r, 0., 0., 0.]
        self.assertLess(max(abs(action(x))), 1e-14)
        jac = np.stack([(action(x+v)-action(x-v))/(2e-7) for v in np.eye(6)*1e-7])
        predicted = [0., 0., c["common"], c["phase"], c["difference"], c["difference"]]
        np.testing.assert_allclose(np.linalg.eigvalsh(jac), sorted(predicted), atol=1e-11)

    def test_positive_contoured_hexagons(self):
        h = Hexagon("even", 13, 24)
        for e in (.0001, .0005):
            r = h.evaluate(e)
            self.assertLess(r["leading_rate"], 0.)
            self.assertLess(r["residual"], 1e-11)
            self.assertLess(max(map(abs, r["translation_rates"])), 1e-9)

    def test_scalar_loses_stability(self):
        h = Hexagon("bulk", 13, 24)
        self.assertLess(h.evaluate(.0005)["leading_rate"], 0.)
        self.assertGreater(h.evaluate(.003)["leading_rate"], 0.)

    def test_returned_direction_is_a_field_eigenvector(self):
        h = Hexagon("even", 13, 24)
        e = .001
        gain = h.c["critical_mu"]*(1+e)
        z, slope, _ = h.solve(gain, h.cubic(e)["cubic_amplitude"])
        row, state = h.spectrum(gain, z, slope, with_direction=True)
        delta = gain*h.apply(slope*state)-state
        self.assertLess(np.linalg.norm(delta-row["leading_rate"]*state), 1e-9)
        self.assertGreater(row["leading_rate"], 0.)
        self.assertGreater(row["difference_share"], .99)

    def test_refined_crossings_and_translation_identity(self):
        path = Path(__file__).resolve().parents[1]/"reports/bressloff-hexagon.json"
        data = json.loads(path.read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(len(data["crossings"]), 6)
        for root in data["crossings"]:
            rows = [r for r in data["rows"]
                    if all(r[k] == root[k] for k in ("kind", "kernel", "n"))]
            start, end = root["bracket"]
            rates = {r["excess"]: r["leading_rate"] for r in rows}
            self.assertLess(rates[start], 0.)
            self.assertGreater(rates[end], 0.)
            roll = next(r for r in rows if r["at_roll_crossing"])
            self.assertLess(roll["leading_rate"], 0.)
            self.assertLess(roll["excess"], root["excess"])
            self.assertGreater(root["difference_share"], .99)
            self.assertLess(abs(root["leading_rate"]), 2e-9)
            self.assertEqual(root["cubic_crossing"] is None, root["kind"] == "even")
            for r in [root, *rows]:
                self.assertEqual(len(r["translation_rates"]), 2)
                self.assertLess(max(map(abs, r["translation_rates"])), 1e-10)
                self.assertLess(r["relative_spread"], 1e-8)


if __name__ == "__main__":
    unittest.main()
