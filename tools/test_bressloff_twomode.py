"""Stationary and spectral checks on the centered two-wave branch."""
import unittest
import numpy as np

from bressloff_twomode import Sheet, examine, missing_rate
from bressloff_emergence import step


class TwoModeTests(unittest.TestCase):
    def test_operator(self):
        for kind in ("odd", "even"):
            a = Sheet(kind, 12, 24, .012)
            rng = np.random.default_rng(42)
            x, y = [rng.standard_normal(a.shape)*.02 for _ in range(2)]
            self.assertAlmostEqual(np.sum(x*a.apply(y)), np.sum(y*a.apply(x)), places=12)
            u = step(x[None], a.kernel, a.mu, 1.e-6, 0.)[0]
            np.testing.assert_allclose((u-x)/1.e-6, a.rhs(x), atol=1.e-7)
            p = a.project(x)
            np.testing.assert_allclose(a.project(p), p, atol=1.e-14)
            np.testing.assert_allclose(a.project(a.rhs(p)), a.rhs(p), atol=1.e-14)

    def test_symmetric_jacobian(self):
        a = Sheet("odd", 12, 24, .002)
        u = a.solve()[0]
        v = np.random.default_rng(12).standard_normal(a.shape)
        h = 1.e-6
        tangent = (a.rhs(u+h*v)-a.rhs(u-h*v))/(2*h)
        root = 1./np.cosh(u)
        np.testing.assert_allclose(a.symmetric(u)(root*v), root*tangent, atol=1.e-9)

    def test_unrestricted_stability(self):
        for kind in ("even", "odd"):
            row = examine(kind, 12, 24, .000001)
            self.assertLess(row["residual"], 1.e-10)
            self.assertLess(row["amplitudes"][2], 1.e-10)
            self.assertGreater(row["amplitudes"][0], .0005)
            self.assertLess(row["translation_residual"], 1.e-7)
            self.assertGreater(row["largest_transverse"], 0.)
            self.assertAlmostEqual(row["largest_transverse"]/row["cubic_inactive_rate"], 1., delta=.02)

    def test_excess_reverses_missing_mode_growth(self):
        for kind in ("even", "odd"):
            row = examine(kind, 12, 24, .012)
            self.assertLess(row["largest_transverse"], -1.e-4)
            self.assertEqual(row["unstable_directions"], 0)
            self.assertEqual(sum(v["translation_share"] > .99 for v in row["eigenpairs"]), 2)

    def test_projected_and_unrestricted_spectra(self):
        row = examine("odd", 12, 24, .002)
        candidates = [v for v in row["eigenpairs"] if v["absent_mode_share"] > .9]
        self.assertEqual(len(candidates), 2)
        self.assertEqual(row["unstable_directions"], 1)
        for pair in candidates:
            rate = missing_rate("odd", .002, pair["absent_cosine_share"] > .5)
            self.assertAlmostEqual(rate, pair["rate"], places=10)
