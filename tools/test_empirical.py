import unittest

import numpy as np
from empirical import pulses, aggregate, ring, annulus, propagation


class EmpiricalTests(unittest.TestCase):
    def test_adjacent_pulses_share_fractional_bin(self):
        x = pulses(10, "N", 2, 6, .125).reshape(6, -1)
        np.testing.assert_allclose(x.mean(axis=1), .3, atol=1e-12, rtol=0.)

    def test_equal_energy(self):
        for hz in (3, 8, 10, 18):
            for mode in 'RNF':
                pulse = pulses(hz, mode, 42, 3, .5)
                self.assertAlmostEqual(pulse.mean(), .3, places=10)
                self.assertTrue(np.all((pulse >= 0) & (pulse <= 1)))
                if mode != 'R':
                    self.assertGreater(np.std(pulse[:2000]-pulse[2000:4000]), .02)

    def test_balance(self):
        rows = [(person, mode, hz, session, [person+session]*4) for person in (1, 2)
                for mode in 'RNF' for hz in [3, 8, 10, 18] for session in (1, 2)]
        self.assertEqual(aggregate(rows)[0]['score'], 3.)
        with self.assertRaises(ValueError):
            aggregate(rows[1:])

    def test_ring_symmetry(self):
        e = ring([(10, 'R', 1)], 2, 1, .6, noise=0.)
        self.assertLess(e[0]['contrast'], 1e-10)
        self.assertTrue(np.isfinite(e[0]['fundamental']))

    def test_speed(self):
        self.assertEqual(len(annulus()), 3)
        self.assertGreater(annulus()[-1]['path_mm'], annulus()[0]['path_mm'])

    def test_travelling_not_standing(self):
        x = np.arange(100)[None, :]*2*np.pi/100
        t = np.arange(2000)[:, None]*2*np.pi/1000
        moving = propagation(np.cos(4*x-2*t), 1., 100.)
        self.assertAlmostEqual(moving["speed_mm_s"], 50.)
        self.assertIsNone(propagation(np.cos(4*x)*np.cos(2*t), 1., 100.)["speed_mm_s"])
        self.assertIsNone(propagation(np.ones((2000, 100)), 1., 100.)["speed_mm_s"])
