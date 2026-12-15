import unittest

from bressloff_oversample_plot import records


class PlotTest(unittest.TestCase):
    def test_comparisons_keep_gain_bandwidth_and_symmetry_fixed(self):
        rows = records()
        self.assertEqual(len(rows), 5 + 6)
        for r in rows:
            self.assertEqual((r["n"], r["excess"]), (99, .10))
        self.assertEqual([r["p"] for r in rows[:5]], [99,150,198,297,396])
        self.assertLess(rows[4]["max_translation_error"], 1.e-12)
        self.assertEqual(sum(r["even_rate"]>0 for r in rows[5:10]), 3)
        self.assertEqual(rows[-1]["p"], 396)
        self.assertAlmostEqual(rows[-1]["even_rate"], -.0015637181, places=9)
