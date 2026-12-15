import unittest

import numpy as np
from bressloff_competition import peaks, domain


class CompetitionTest(unittest.TestCase):
    def test_signed_mode_and_conjugate_count(self):
        c = domain("odd", 13, .95)
        i,j = np.indices((c["n"],)*2)*2*np.pi/c["n"]
        u = (3+np.cos(i-2*j)+2*np.sin(3*j))[...,None]*np.ones(24)
        a,b = peaks(c,u)[:2]
        self.assertEqual(a["mode"], [0,3])
        self.assertEqual(b["mode"], [1,-2])
        self.assertAlmostEqual(a["share"], .8)
        self.assertAlmostEqual(b["share"], .2)
        self.assertAlmostEqual(b["q_ratio"], np.sqrt(7)/(3*.95))
        self.assertAlmostEqual(a["q_ratio"], 1/.95)

    def test_reject_flat_field(self):
        with self.assertRaises(ValueError):
            peaks(domain("even",13,1.05), np.zeros((39,39,24)))
