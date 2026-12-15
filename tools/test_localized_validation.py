import unittest

import numpy as np

from localized_validation import pole, mackay, periodic_field, split_gain, front


class LocalizedTests(unittest.TestCase):
    def test_quartic_and_dilation(self):
        for frequency in [2, 20, 100]:
            z = pole(frequency, .2)
            v = np.exp(-(.2 * z)**2)
            self.assertAlmostEqual((v-v**4).real, 1)
            self.assertAlmostEqual(abs((v-v**4).imag), frequency)
            self.assertAlmostEqual(pole(frequency, .4), z/2)
            self.assertGreater(z.real, 0)
            self.assertGreater(z.imag, 0)

    def test_exact_spatial_gain(self):
        self.assertAlmostEqual(split_gain(0., .4), 0.)
        self.assertAlmostEqual(split_gain(1., 1.), np.exp(-1)-np.exp(-2))
        self.assertAlmostEqual(split_gain(1., .16, 4), np.exp(-.16)-np.exp(-.64))

    def test_unperturbed_grating(self):
        for kind in ['linear', 'saturating']:
            ctrl = mackay('rays', kind, .025, False, False)
            self.assertLess(ctrl['zero_shift_max'], 1e-10)
            trial = mackay('rays', kind, .025, True, False)
            self.assertGreater(trial['zero_shift_max'], .0001)
            self.assertLess(trial['residual'], 1e-8)

    def test_period_closure(self):
        p = periodic_field('linear', 160, 12, 12)
        self.assertLess(p['closure'], 1e-6)
        self.assertLess(p['far_field_amplitude_error'], .0001)
        self.assertGreater(p['far_field_amplitude'], 0)

    def test_linear_front(self):
        fixed = front(.2, 0)
        moving = front(.2, 100)
        self.assertIsNone(fixed['log_radius_velocity'])
        self.assertGreater(moving['min_band_amplitude'], 1e-12)
        self.assertAlmostEqual(moving['log_radius_velocity']*2,
                               front(.4, 100)['log_radius_velocity'], places=5)
        self.assertAlmostEqual(front(.2, 100, 8192)['log_radius_velocity'],
                               moving['log_radius_velocity'], delta=.1)
