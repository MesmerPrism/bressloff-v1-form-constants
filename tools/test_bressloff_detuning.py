import unittest

from bressloff_detuning import analyze


class DetuningTest(unittest.TestCase):
    def test_baseline_and_translation_filter(self):
        row = analyze("odd", 12, 1.)
        self.assertAlmostEqual(row["shape_rate"], -.000488, places=5)
        self.assertAlmostEqual(row["side_rate"], -.001703, places=5)
        self.assertEqual(len(row["sectors"]), 4)
        self.assertEqual(row["side_rate"], max(s["rate"] for s in row["sectors"]))
        self.assertEqual(row["leading"], max(row["side_rate"], row["shape_rate"]))
        self.assertLess(row["probe"]["absolute_error"], 1.e-7)

    def test_change_in_allowed_wave(self):
        short = analyze("even", 12, .95)
        long = analyze("even", 12, 1.05)
        self.assertEqual(short["mu"], long["mu"])
        self.assertNotEqual(short["side_rate"], long["side_rate"])
        for row in (short, long):
            self.assertLess(row["probe"]["tiled_residual"], 1.e-9)
            self.assertLess(row["probe"]["absolute_error"], 1.e-7)
            self.assertLess(row["residual"], 5.e-13)
