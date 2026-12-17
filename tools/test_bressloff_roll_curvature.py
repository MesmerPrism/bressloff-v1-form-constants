import importlib.util
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("curvature", HERE/"bressloff_roll_curvature.py")
curvature = importlib.util.module_from_spec(spec)
spec.loader.exec_module(curvature)


class AnalyticIdentityTests(unittest.TestCase):
    def test_zero_bias_analytic_identities(self):
        x, bias = .37, 0.
        t = np.tanh(x)
        one = 1-t*t
        r, r1, r2, r3 = curvature.response_derivatives(x, bias)
        self.assertAlmostEqual(r, t, places=14)
        self.assertAlmostEqual(r1, one, places=14)
        self.assertAlmostEqual(r2, -2*t*one, places=14)
        self.assertAlmostEqual(r3, 4*t*t*one-2*one*one, places=14)

    def test_normalization_and_metadata_contract(self):
        self.assertEqual(curvature.response_derivatives(0., 0.)[0], 0.)
        self.assertEqual(curvature.response_derivatives(0., 0.)[1], 1.)

    def test_nonzero_bias_derivative_regression(self):
        values = curvature.response_derivatives(.37, .01)
        expected = (0.3552492654353226, 0.8809155649204292,
                    -0.6082083144771712, -1.131945528093246)
        np.testing.assert_allclose(values, expected, rtol=2e-14, atol=2e-14)

    def test_newton_rhs_moves_nonzero_start_to_linear_root(self):
        # F(z)=2z-6, z=1: the Newton correction is +2, not -2.
        z = 1.0
        residual = 2.0*z-6.0
        delta = curvature._newton_rhs(residual)/2.0
        self.assertAlmostEqual(z+delta, 3.0, places=14)


if __name__ == "__main__":
    unittest.main()
