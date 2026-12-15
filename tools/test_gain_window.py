import unittest

import numpy as np
from gain_window import candidates, growth, GAIN
from drive_sensitivity import settle


class GainTest(unittest.TestCase):
    def test_selective_branches(self):
        rows = candidates()
        self.assertEqual(len(rows),4)
        for hz in (11,40):
            start = settle(hz,rows,128,seconds=12)[-1,:,0].T
            rates, closure = growth(rows,hz,128,start)
            self.assertLess(max(closure),1e-6)
            for i,r in enumerate(rows):
                ref=next(f["periodic"] for f in r["frequencies"] if f["hz"]==hz)
                for j,arm in [(0,"rule"),(-1,"coupled")]:
                    self.assertAlmostEqual(rates[i,j],ref[arm]["rate_per_s"],places=4)
            self.assertEqual(rates.shape,(4,len(GAIN)))
