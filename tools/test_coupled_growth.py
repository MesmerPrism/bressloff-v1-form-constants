import unittest

import numpy as np
from coupled_growth import operators, measure


class GrowthTests(unittest.TestCase):
    def test_operator(self):
        k, ge, gi, h = operators()
        self.assertAlmostEqual(ge[0],1.)
        self.assertAlmostEqual(gi[0],1.)
        self.assertEqual(h[0],0.)
        j = np.flatnonzero((k[:,0]==4)&(k[:,1]==0))[0]
        self.assertAlmostEqual(h[j],.25)
        self.assertTrue(np.all(gi <= ge+2e-5))

    def test_growth(self):
        q = measure(11,64,seconds=1)
        self.assertTrue(np.isfinite(q["coupled"]["rate_per_s"]))
        self.assertNotEqual(q["coupled"]["mode"],[0,0])
        self.assertGreater(q["coupled"]["rate_per_s"],-100)
