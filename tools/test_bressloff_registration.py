"""Private-data-free tests for the registration diagnostics."""
import unittest
import numpy as np

from bressloff_registration import (SIDE, audit, edge_dice, harmonic_delta, pack,
                                     phase_shift, radial_origin, render_scalar,
                                     render_segments, scalar_registered, sites)


class RegistrationTests(unittest.TestCase):
    def test_packed_bits(self):
        import base64
        a = np.eye(SIDE, dtype=bool)
        raw = base64.b64decode(pack(a))
        self.assertEqual(len(raw), 4608)
        self.assertEqual(raw[0], 128)
        self.assertTrue(np.array_equal(np.unpackbits(np.frombuffer(raw, np.uint8)), a.ravel()))

    def test_edge_pairs_not_pixels(self):
        a = np.array([[0, 0], [1, 1]], bool)
        self.assertEqual(edge_dice(a, ~a), 1)
        self.assertEqual(edge_dice(a, a.T), 0)

    def test_high_order_alias(self):
        a = render_scalar([(0, 36)], [0])
        b = render_scalar([(0, 36)], [np.deg2rad(36)])
        self.assertAlmostEqual(harmonic_delta(a, b, 36), 1., delta=.03)
        self.assertEqual(audit(a, a)["passed_metric_count"], 6)
        self.assertGreater(a[:25, :25].sum(), 0)

    def test_phase_shift(self):
        k = np.array([[12, 0], [0, 18]])
        origin = np.array([.125, -.2])
        points = np.mgrid[-4:5, -4:5].reshape(2, -1).T
        x = (points+origin)*2*np.pi @ np.linalg.inv(k.T)
        np.testing.assert_allclose(phase_shift(x, k), origin, atol=1e-12)

    def test_scalar_fit_on_known_phase(self):
        target = render_scalar([(0., 36.)], [np.pi/2])
        registered, _ = scalar_registered([(0., 36.)], target, np.zeros(2))
        self.assertLess(harmonic_delta(registered, target, 36), .03)

    def test_registration_recovers_common_radial_origin(self):
        k = np.array([[12, 0], [0, 18]])
        layers = [(k, np.array([0., .5]), 0.), (k, np.array([.5, 0.]), np.pi/2)]
        p, a = sites(layers, .137)
        delta, cost = radial_origin(layers, p, a+np.pi/4, np.pi/4)
        self.assertAlmostEqual(delta, .137, delta=.0001)
        self.assertLess(cost, 1e-6)

    def test_square_and_width(self):
        k = np.array([[36, 0], [0, 36]])
        points, axes = sites([(k, np.zeros(2), np.pi/4)])
        self.assertGreater(np.max(np.exp(points[:, 0])), 1.3)
        self.assertEqual(len(points), len(axes))
        fine = render_segments(points, axes, 14., 1.)
        wide = render_segments(points, axes, 14., 2.)
        self.assertGreater(wide.sum(), fine.sum())


if __name__ == "__main__":
    unittest.main()
