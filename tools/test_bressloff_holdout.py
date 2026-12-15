import unittest

import numpy as np

from bressloff_holdout import (fit_axes, axial_error, fit_scalar, scalar_response,
                                fit_lattice, lattice_response, cross_moment, compare_roll_pair)
from bressloff_branches import thresholds, odd_spectrum


class TransferTests(unittest.TestCase):
    def test_roll_pair_disambiguates_axes_and_rejects_repeated_matches(self):
        x = np.array([[0., 0.], [1., 1.]])
        a = np.array([0., np.pi/2])
        result = compare_roll_pair([(x, a), (x[::-1], a[::-1]+np.pi/4)])
        self.assertAlmostEqual(result["mean_axial_difference_deg"], 45.)
        with self.assertRaises(ValueError):
            compare_roll_pair([(x*0., a), (x, a)])

    def test_cross_phase_tracks_two_perpendicular_arms(self):
        for phase in (0., np.pi/8, -np.pi/8, np.pi/4):
            image = np.zeros((192, 192), np.uint8)
            for y in range(2, 192, 4):
                for x in range(2, 192, 4):
                    image[y, x] = 255
                    angle = phase+np.angle(x-95.5+1j*(95.5-y))
                    for j in range(4):
                        z = np.exp(1j*(angle+j*np.pi/2))
                        image[y-round(z.imag), x+round(z.real)] = 255
            m = cross_moment(image, 4, [0., 0.])
            self.assertGreater(abs(m), .45)
            self.assertLess(axial_error(np.angle(m)/4, 2, phase), 1.)
        with self.assertRaises(ValueError):
            cross_moment(image*0, 4, [0., 0.])

    def test_roll_is_36_cycles_and_requires_same_frequency(self):
        y, x = np.indices((180, 180))
        fit = fit_scalar(np.cos(2*np.pi*36*y/180), 1)
        theta = 2*np.pi*np.arange(720)/720
        z = np.tile(np.cos(36*theta), (32, 1))
        logs = np.linspace(-2., 0., 32)
        self.assertAlmostEqual(fit[0][0], 0., places=4)
        self.assertEqual(fit[0][1], 36)
        self.assertGreater(scalar_response(z, logs, fit[0]), 0.49)
        self.assertLess(scalar_response(z, logs, (0., 35)), 1e-10)

    def test_separable_lattice_is_translation_invariant(self):
        x, y = np.meshgrid(np.arange(18)/18, np.arange(36)/36)
        points = np.column_stack((x.ravel(), y.ravel()))*2*np.pi
        k = fit_lattice(points)
        self.assertAlmostEqual(np.linalg.norm(k), 18., places=4)
        self.assertGreater(lattice_response(points+2.7, k), 0.999)
        self.assertLess(lattice_response(points, (k[0], k[1]+1)), 1e-10)

    def test_axial_angle_is_periodic_and_transport_matters(self):
        angle = np.repeat([np.pi/4, -np.pi/4], 90)
        order, phase = fit_axes(angle)
        self.assertEqual(order, 2)
        theta = np.arange(len(angle))*np.pi/180
        moved = angle + theta + np.pi
        self.assertAlmostEqual(axial_error(moved-theta, order, phase), 0., places=7)
        self.assertAlmostEqual(axial_error(moved, order, phase), 22.5)
        with self.assertRaises(ValueError):
            fit_axes(np.arange(0., np.pi, np.pi/40))


class BranchTests(unittest.TestCase):
    def test_q_zero_and_bulk_curve(self):
        thresholds_at_q = thresholds(np.array([0., 1., 2.]), 1.)
        for curve in thresholds_at_q:
            self.assertAlmostEqual(curve[0], 1.)
        even, odd, bulk = thresholds_at_q
        self.assertLess(odd[1], bulk[1])
        self.assertLess(bulk[1], even[1])
        self.assertEqual(np.argmin(thresholds(np.linspace(0., 4., 201), 0.)[2]), 0)

    def test_independent_odd_quintic_eigenvalues(self):
        for eta in [-0.1, 0., 0.1]:
            for triangle in [False, True]:
                values = odd_spectrum(0.38, 0.18, eta, triangle, 0.1)
                self.assertEqual(len(values), 6)
                expected = 6*eta*0.1**4*(1 if triangle else -1)
                self.assertLess(min(abs(values - expected)), 1e-9)
                self.assertEqual(int((abs(values) < 1e-9).sum()), 2 if eta else 3)
                self.assertEqual(int((values > 1e-9).sum()), int(expected > 0.))
        self.assertEqual(int((odd_spectrum(0.38, 0.21, 0.1, False, 0.1)>1e-9).sum()), 2)
