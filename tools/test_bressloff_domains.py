import base64
import unittest

import bressloff_emergence as em
import numpy as np

import bressloff_domains as domains


class DomainTest(unittest.TestCase):
    def setUp(self):
        self.x, self.y = np.indices((27, 27)) * (2*np.pi / 27)

    def test_off_star_roll_on_square(self):
        c = em.setup("bulk", 90, cells=3)
        u = 4 + np.cos(3*self.x - self.y)
        r = domains.measure(c, u[..., None])
        self.assertAlmostEqual(r["peak"]["q"], c["critical_q"] * np.sqrt(10)/3)
        self.assertAlmostEqual(r["peak"]["azimuth_deg"], 161.56505118)
        self.assertAlmostEqual(r["peak"]["share"], 1.)
        self.assertAlmostEqual(r["rms"], np.sqrt(.5))
        self.assertAlmostEqual(r["ring_share"], 1.)
        self.assertAlmostEqual(r["narrow_share"], 0.)
        self.assertAlmostEqual(r["star_share"], 0.)
        self.assertAlmostEqual(r["angular_share"][11], 1.)
        self.assertAlmostEqual(r["local_coherence"], 1.)

    def test_oblique_metric_and_orientation_channels(self):
        c = em.setup("odd", 120, cells=3)
        v = np.sin(np.arange(24)*np.pi/12 - 2*np.pi/3)
        u = np.cos(3*self.x+3*self.y)[..., None] * v
        r = domains.measure(c, u)
        self.assertAlmostEqual(r["star_share"], 1., places=2)
        self.assertAlmostEqual(r["peak"]["azimuth_deg"], 60.)
        self.assertAlmostEqual(r["peak"]["q"], c["critical_q"])
        self.assertEqual(r["peak"]["parity"], "odd")
        self.assertAlmostEqual(r["local_coherence"], 1.)
        self.assertAlmostEqual(r["local_angular_share"][4], 1.)

    def test_two_perpendicular_rolls_and_out_of_band(self):
        c = em.setup("bulk", 90, cells=3)
        u = np.cos(3*self.x) + np.cos(3*self.y) + 2*np.cos(6*self.y)
        r = domains.measure(c, u[..., None])
        self.assertAlmostEqual(r["ring_share"], 1/3)
        self.assertAlmostEqual(r["angular_share"][0], 1/6)
        self.assertAlmostEqual(r["angular_share"][6], 5/6)
        self.assertAlmostEqual(r["global_coherence"], 2/3)

    def test_reference_checks_detect_drift(self):
        c = em.setup("bulk", 90, cells=3)
        ref = em.run(c, em.EPS, [11], end=400)[0]
        row = domains.integrate(c, [11], end=400)[0]
        self.assertTrue(domains.matches(row, ref))
        self.assertEqual(len(base64.b64decode(row["local_xy_i8"])), 27*27*2)
        ref["rms"][-1] *= 2
        self.assertFalse(domains.matches(row, ref))
