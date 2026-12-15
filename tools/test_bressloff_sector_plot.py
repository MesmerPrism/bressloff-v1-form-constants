import math
import unittest

from bressloff_sector_plot import records


class PlotTests(unittest.TestCase):
    def test_comparison_keys_and_half_lives(self):
        rows=records()
        self.assertEqual(len(rows),64)
        self.assertEqual({r["modes"] for r in rows},{99,135,171})
        self.assertEqual(len({(r["modes"],r["period"],r["i"],r["j"]) for r in rows}),64)
        self.assertEqual(sum(r["period"]==128 for r in rows),15)
        for r in rows:
            self.assertLess(r["growth_rate"],0.)
            self.assertAlmostEqual(r["half_life"]*r["growth_rate"],-math.log(2.))
