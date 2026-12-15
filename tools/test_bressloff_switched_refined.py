import unittest

import numpy as np

import bressloff_switched_refined as study


class SwitchedRefinedTests(unittest.TestCase):
    def test_exact_gain_derivative_identity(self):
        h = study.b.Hexagon("even", 9, 48)
        u = np.random.default_rng(42).standard_normal(h.mode.shape) * .1
        e, dx = .1, 1.e-5
        def rhs(gain):
            return study.Padded(h, 5*h.n, gain).rhs(u)
        np.testing.assert_allclose((rhs(e)+u)/(1+e), (rhs(e+dx)-rhs(e-dx))/(2*dx),
                                   atol=1e-10, rtol=0.)

    def test_tangent_has_requested_scaling(self):
        previous = np.ones((3, 3, 1))
        endpoint = previous + .01
        du, de = study.tangent(endpoint, previous)
        self.assertGreater(de, 0.)
        self.assertAlmostEqual(np.sqrt(np.mean(du*du)/np.mean(endpoint**2) + (de/.01)**2), 1.)

    def test_metadata_constants(self):
        self.assertEqual(study.DS, .10)
        self.assertEqual(study.PHYSICAL_TOL, 1.e-10)
        self.assertEqual(study.PREVIOUS_GAIN, 0.09905394566997487)


if __name__ == "__main__":
    unittest.main()
