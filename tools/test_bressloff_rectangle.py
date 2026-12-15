import json
from pathlib import Path
import unittest

from bressloff_hexagon import Hexagon
import bressloff_rectangle as rect


class RectangleTest(unittest.TestCase):
    def test_refined_overlap_and_loss_of_hexagon_stability(self):
        data = json.loads((Path(__file__).resolve().parents[1]
                           /"reports"/"bressloff-rectangle.json").read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        rows = {(r["ratio"], r["n"]): r for r in data["rows"] if r["kind"] == "even"}
        for r in (.25, .5, .65, .7, .9, 1.1):
            coarse, fine = rows[r, 17], rows[r, 19]
            self.assertLess(abs(coarse["excess"]-fine["excess"]), 1.e-9)
            self.assertLess(abs(coarse["leading_rate"]-fine["leading_rate"]), 1.e-9)
            self.assertEqual(fine["leading_rate"] < 0, r < .7)
            self.assertLess(max(map(abs, fine["translation_rates"])), 1.e-9)
            self.assertLess(fine["eigen_residual"], 1.e-10)
        self.assertLess(rows[.5, 19]["hexagon_rate"], 0.)
        self.assertGreater(rows[.25, 19]["hexagon_rate"], 0.)
        self.assertGreater(rows[.25, 19]["roll_rate"], 0.)

    def test_skip_equal_or_nonpositive_ratio(self):
        h = Hexagon("even", 13, 24)
        for r in (0., 1., float("nan")):
            with self.assertRaises(ValueError):
                rect.solve(h, r)

    def test_scalar_unequal_branch(self):
        h = Hexagon("bulk", 13, 24)
        for ratio in (.9, 2.):
            row = rect.solve(h, ratio)
            x, y, z = row["amplitudes"]
            self.assertAlmostEqual(x/y, ratio, places=5)
            self.assertAlmostEqual(y, z, places=8)
            if ratio == 2.:
                self.assertLess(abs(x-h.eta/h.d), .001)
            self.assertGreater(row["leading_rate"], 0.)
            self.assertLess(row["residual"], 1.e-11)

    def test_decay_of_rectangular_perturbation(self):
        row = rect.solve(Hexagon("even", 13, 24), .5)
        self.assertLess(row["leading_rate"], -1.e-6)
        self.assertLess(abs(row["probe"]["observed"]-row["leading_rate"]), 1.e-8)
        self.assertLess(row["hexagon_rate"], 0.)
        self.assertGreater(row["roll_rate"], 0.)

    def test_near_contoured_hexagon(self):
        h = Hexagon("even", 17, 24)
        for ratio in (.9, 1.1):
            row = rect.solve(h, ratio)
            x, y, z = row["amplitudes"]
            self.assertGreater(min(x, y, z), .005)
            self.assertAlmostEqual(x/y, ratio, places=5)
            self.assertAlmostEqual(y, z, places=8)
            self.assertTrue(.0005 < row["excess"] < .001)
            self.assertLess(row["residual"], 1.e-11)
