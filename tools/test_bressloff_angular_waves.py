import unittest

import numpy as np
from scipy.signal import resample

import bressloff_angular_waves as waves


class AngularWaveTests(unittest.TestCase):
    def test_signed_mode_overlap_and_outer_shell(self):
        rng = np.random.default_rng(42)
        a = rng.standard_normal((9, 9, 6))
        b = resample(resample(a, 13, axis=0), 13, axis=1)
        b += .2 * np.cos(2*np.pi*6*np.arange(13)/13)[:, None, None]
        result = waves.spatial_energy(a, b)
        self.assertAlmostEqual(result["outside_rms"], .2/np.sqrt(2))
        self.assertLess(result["shared_rms"], 2e-15)
        self.assertAlmostEqual(result["relative"], (.2/np.sqrt(2))/np.sqrt(np.mean(b**2)))
        with self.assertRaises(ValueError):
            waves.spatial_energy(b, a)

    def test_projection_with_known_critical_wave(self):
        n, m = 11, 48
        axis = waves.axis(m, 1.0036017573926368)
        x = 2*np.pi*np.arange(n)/n
        field = .06 * np.cos(x)[:, None, None] * axis[None,None,:] * np.ones((1,n,1))
        self.assertAlmostEqual(waves.measure(field, axis)["projection"], .03)
        self.assertAlmostEqual(waves.measure(-field, axis)["projection"], -.03)

    def test_lost_weak_wave_is_visible_even_with_small_total_error(self):
        x = 2*np.pi*np.arange(11)/11
        weak = .00001 * np.cos(x)[:, None, None]
        a = np.broadcast_to(np.cos(x)[None,:,None], (11,11,48))
        b = a + weak * waves.axis(48, 1.0036017573926368)
        changes = waves.compare(a, b, 1.0036017573926368)
        self.assertLess(changes["field"], .001)
        self.assertAlmostEqual(changes["wave"], 1.)
        self.assertAlmostEqual(changes["projection"], 1.)
        self.assertFalse(changes["within"])
