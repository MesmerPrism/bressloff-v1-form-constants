import unittest

import numpy as np
from bressloff_oblique import solve, stability
from bressloff_competition import peaks


class ObliqueTest(unittest.TestCase):
    def test_direct_stationary_state(self):
        c, u, history = solve("odd", 9)
        self.assertLess(history[-1], 5.e-12)
        a,b = peaks(c,u)[:2]
        self.assertEqual({tuple(a["mode"]),tuple(b["mode"])}, {(3,3),(3,1)})
        self.assertGreater(min(a["share"],b["share"]),.40)
        np.testing.assert_allclose(u,np.roll(u[::-1,::-1],(1,1),axis=(0,1)),atol=1.e-12)
        rates = stability(c,u)
        self.assertEqual(len(rates["translations"]),2)
        self.assertLess(rates["max_residual"],1.e-9)
