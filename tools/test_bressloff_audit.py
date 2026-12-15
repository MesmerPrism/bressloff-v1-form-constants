import unittest

from bressloff_audit import cubic, even_profile, exchange, signed_power
import numpy as np


class AuditTest(unittest.TestCase):
    def test_roll_translation_reflection_and_parity(self):
        x, y = np.indices((16, 16)).reshape(2, -1)*np.pi/8
        xy = np.column_stack((x, y))
        keep = np.isclose(np.sin(2*x+y), 0.)
        xy = xy[keep]+[.4, .1]
        k = np.array([2., 1.])
        axis = np.arctan2(1, 2)+(np.cos(2*x+y)[keep] < 0)*np.pi/2
        self.assertAlmostEqual(signed_power(xy, axis, k)["signed_power"], 1.)
        self.assertAlmostEqual(signed_power(xy, axis+np.pi/4, -k)["signed_power"], -1.)
        self.assertAlmostEqual(signed_power(xy, axis, [-2., 1.])["magnitude"], 0.)
        self.assertAlmostEqual(signed_power(xy*[-1, 1], -axis, [-2., 1.])["signed_power"], 1.)

    def test_real_space_projection(self):
        phi = np.pi*np.arange(96)/96
        for harmonic in (-.03, 0., .03):
            u = np.cos(2*phi)+harmonic*np.cos(6*phi)
            measured = cubic(u)
            ref = np.mean(2*(u*np.roll(u, 64))**2-u**4)
            self.assertAlmostEqual(measured["gap"], ref, delta=1e-8)
            self.assertAlmostEqual(measured["gamma0"], np.mean(u**4), delta=1e-8)
            self.assertAlmostEqual(ref, -harmonic, delta=.002)
        with self.assertRaises(ValueError):
            cubic(np.ones(31))

    def test_contoured_sign(self):
        for ratio in (.01, .4):
            gap = cubic(even_profile(96, 1., ratio))["gap"]
            self.assertLess(gap, 0.)
            self.assertIsNone(exchange(.375, gap, .01))

    def test_nonunit_roll_exchange(self):
        own = .8**4
        coeff = cubic(np.full(96, .8))
        self.assertAlmostEqual(coeff["gap"], own, delta=1e-8)
        row = exchange(own, own, .01)
        lo, at, hi = row["growth_around_threshold"]
        self.assertGreater(lo, 0.)
        self.assertAlmostEqual(at, 0., delta=1e-15)
        self.assertLess(hi, 0.)
        self.assertLess(row["growth_printed"], 0.)


if __name__ == "__main__":
    unittest.main()
