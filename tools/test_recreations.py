import unittest

import numpy as np
from recreations import features, paired, TRIAL


class RecreationTests(unittest.TestCase):
    def test_interface_double_suffix(self):
        trial = TRIAL.fullmatch("participant_abcd_condition_4_trialn_4_2025-01-01T10-00-00-000Z.png_img.png")
        self.assertEqual(trial.groups(), ("abcd", "4", "4"))

    def test_orientation(self):
        y, x = np.mgrid[-1:1:192j, -1:1:192j]
        rings = features(np.cos(np.hypot(x, y)*24))
        rays = features(np.cos(np.arctan2(y, x)*12))
        self.assertGreater(rings["ring_bias"], .95)
        self.assertLess(rays["ring_bias"], -.95)
        self.assertAlmostEqual(rings["ring_bias"], features(-np.cos(np.hypot(x,y)*24))["ring_bias"])
        self.assertEqual(features(np.ones_like(x))["ring_bias"], 0)

    def test_pairing(self):
        records = {p:{f:[{"value": p*f}]*count for f,count in [(11,3),(40,3),(80,1)]}
                   for p in (1,2)}
        self.assertEqual(paired(records)["value"]["difference_11_40"], -43.5)
        records[1][11].pop()
        with self.assertRaises(ValueError):
            paired(records)
