import unittest

import numpy as np

import bressloff_resolvent as r
import bressloff_bandwidth as bw
import bressloff_wider as wider


class ResolventTests(unittest.TestCase):
    def test_native_quadrature_and_fft_alignment(self):
        h = bw.b.Hexagon("even", 9, 24)
        shift = (.13, -.09)
        ours = r.high_order_diag(h, 5, shift, 96, radius_cap=12)
        ix = np.rint(np.fft.fftfreq(5) * 5)
        native = wider.symbol(h, ix, ix, shift, 96)
        self.assertTrue(np.allclose(r.centered_to_fft(ours), native, atol=2e-13))
        nodes, weights = np.polynomial.legendre.leggauss(96)
        self.assertAlmostEqual(float(weights.sum()), 2.0)
        self.assertLess(float(ours.max()), .2)

    def test_complex_h_action_is_hermitian(self):
        field = r.synthetic_field(5, 3, np.random.default_rng(4))
        self.assertLess(r.check_complex_action(field, .07), 1e-10)

    def test_complex_shifted_resolvent_action_is_hermitian(self):
        h = bw.b.Hexagon("even", 9, 24)
        field = r.synthetic_field(9, 24, np.random.default_rng(6))
        field["diag"] = r.high_order_diag(h, 9, (.13, -.09), 96, radius_cap=12)
        self.assertLess(r.check_complex_resolvent(field, .07), 1e-10)

    def test_variational_expression_is_a_lower_bound(self):
        field = r.synthetic_field(5, 3, np.random.default_rng(5))
        p, m = 5, 3
        b = np.ones((p, p, m), dtype=float) * .03
        result = r._variational_trial(np.ones(p*p*m, dtype=complex), field["slope"], field["local"], .9, .07, stride=2)
        self.assertLessEqual(result["lower_bound"], result["cross_term"] + 1e-12)
        self.assertGreaterEqual(result["y_h_y"], 0.0)

    def test_stride_one_variational_value_matches_dense_inverse(self):
        rng = np.random.default_rng(22)
        field = r.synthetic_field(3, 2, rng)
        w = rng.normal(size=18) + 1j * rng.normal(size=18)
        got = r._variational_trial(w, field["slope"], field["local"], .9, .07, stride=1, tile=2)
        physical = np.fft.ifft2(w.reshape(3, 3, 2), axes=(0, 1), norm="ortho").reshape(9, 2)
        direct = 0.0
        for i, s in enumerate(field["slope"].reshape(-1, 2)):
            h = np.diag(1/s) - .9*(field["local"] + .07*np.eye(2))
            direct += np.vdot(physical[i], np.linalg.solve(h, physical[i])).real
        self.assertAlmostEqual(got["lower_bound"], direct, places=10)
        self.assertLess(got["variational_relative_defect"], 1e-12)

    def test_no_trial_certification_is_exposed(self):
        self.assertFalse(r.report.__doc__ is not None and "certified" in r.report.__doc__)
        self.assertTrue(r.check_lifted_congruence())


if __name__ == "__main__":
    unittest.main()
