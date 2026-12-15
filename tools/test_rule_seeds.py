import unittest

import numpy as np

from rule_seeds import spectrum


class SeedAnalysis(unittest.TestCase):
    def test_stripe_wavevector_is_axial_and_phase_invariant(self):
        y, x = np.indices((40, 40))
        for kx, ky in [(0, 3), (2, -2), (3, 0), (1, 2)]:
            z = np.cos(2*np.pi*(kx*x + ky*y)/40)
            row = spectrum(np.stack([z, -z, 4+z]))
            self.assertEqual(row["wavevector"], [kx, ky])
            self.assertAlmostEqual(row["paired_power_fraction"], 1.)

    def test_zero_field_has_no_orientation(self):
        self.assertIsNone(spectrum(np.ones((8, 40, 40))))

    def test_two_modes_share_power(self):
        y, x = np.indices((40, 40))
        z = np.cos(2*np.pi*x/40) + np.sin(2*np.pi*y/40)
        self.assertAlmostEqual(spectrum(z[None])["paired_power_fraction"], .5)
