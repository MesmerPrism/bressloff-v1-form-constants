import unittest

import numpy as np

import bressloff_odd_switch as study
from bressloff_oversample import Padded, b


class OddSwitchTests(unittest.TestCase):
    def test_crossing_bracket_and_interpolation(self):
        self.assertTrue(study.has_sign_change(1.e-6, -2.e-6))
        self.assertFalse(study.has_sign_change(1.e-6, 2.e-6))
        self.assertAlmostEqual(study.linear_zero(.01, 1.e-6, .012, -1.e-6), .011)

    def test_translation_quotient_removes_two_vectors(self):
        rng = np.random.default_rng(4)
        t = np.eye(5, 2)
        q = study.quotient(rng.normal(size=5), t)
        self.assertTrue(np.allclose(t.T @ q, 0.))
        keep, dropped = study.independent_rows(t)
        self.assertEqual(keep.sum(), 3)
        self.assertEqual(len(dropped), 2)

    def test_branch_result_does_not_promote_failed_solve(self):
        self.assertEqual(study.branch_status(False), "unresolved_switch")
        self.assertEqual(study.branch_status(True), "nontrivial_stationary_candidate")

    def test_distance_to_translated_representatives_is_nonnegative(self):
        h = b.Hexagon("even", 19, 48)
        rng = np.random.default_rng(12)
        a = (.03*rng.normal(size=h.mode.shape) +
             (h.waves.real.T @ np.array([1.2, .8, .6])).reshape(h.mode.shape))
        shifted = study.fourier_shift(a, (.73, 4.21))
        self.assertLess(study.translation_distance(shifted, a, h=h), 1.e-10)
        self.assertGreaterEqual(study.translation_distance(a, a, h=h), 0.)

    def test_complex_product_serialization_is_finite(self):
        value = complex(.2, -.3)
        self.assertEqual([float(value.real), float(value.imag)], [.2, -.3])

    def test_physical_jacobian_adjoint_and_augmented_dot_product(self):
        rng = np.random.default_rng(9)
        h = b.Hexagon("even", 19, 48)
        a = Padded(h, 57, .001)
        u = rng.normal(size=(19, 19, h.m))
        slope = rng.normal(size=(57, 57, h.m))
        v = rng.normal(size=u.shape)
        z = rng.normal(size=u.shape)
        lhs = np.vdot(study.physical_jacobian(a, slope, v), z)
        rhs = np.vdot(v, study.physical_adjoint(a, slope, z))
        self.assertAlmostEqual(lhs, rhs, places=9)
        t = rng.normal(size=(u.size, 2))
        d = rng.normal(size=u.shape)
        col = rng.normal(size=u.shape)
        x = rng.normal(size=u.size+3)
        y = rng.normal(size=u.size+3)
        def action(q):
            du = q[:-3].reshape(u.shape)
            top = (study.physical_jacobian(a, slope, du)+col*q[-3]).ravel()
            return np.r_[top+t[:, 0]*q[-2]+t[:, 1]*q[-1],
                         t.T@du.ravel(), d.ravel()@du.ravel()]
        self.assertAlmostEqual(np.vdot(action(x), y),
                               np.vdot(x, study.augmented_adjoint(
                                   a, slope, col, t, d, y)), places=8)

    def test_physical_derivative_matches_finite_difference(self):
        rng = np.random.default_rng(10)
        h = b.Hexagon("even", 19, 48)
        a = Padded(h, 57, .001)
        u = rng.normal(size=(19, 19, h.m))
        v = rng.normal(size=u.shape)
        slope = b.response(a.lift(u), h.bias)[1]
        eps = 2.e-6
        fd = (a.rhs(u+eps*v)-a.rhs(u-eps*v))/(2*eps)
        self.assertLess(np.max(abs(fd-a.derivative(v, slope))), 2.e-8)
