import math
import unittest

import numpy as np

import nicks_validation as n
import nicks_localized as loc


class TestNicks(unittest.TestCase):
    def test_stationary_exchange_and_sign_symmetry(self):
        for h in [0.0, 0.15, 0.3, 0.5]:
            p = n.static_coefficients(h, 0.75)
            self.assertTrue(np.allclose(p, n.static_coefficients(-h, 0.75)))
        beta, a, b = n.static_coefficients(0, 0.75)
        self.assertAlmostEqual(b / a, 2.0)
        self.assertAlmostEqual(0.3 / beta, 0.6955065457778654, places=9)
        low = n.stationary(0.3, 0.1, (beta, a, b))
        high = n.stationary(0.3, 1.1, (beta, a, b))
        self.assertLess(low["oblique"]["max_eigenvalue"], 0)
        self.assertGreater(low["rectangle"]["max_eigenvalue"], 0)
        self.assertLess(high["rectangle"]["max_eigenvalue"], 0)
        self.assertIsNone(high["oblique"])
        self.assertIsNone(n.static_coefficients(0.15, 0.5))

    def test_adapted_branches_solve_both_complex_equations(self):
        for h in (0, 0.05):
            branches = n.dynamic_branches(h)
            self.assertAlmostEqual(branches["lambda"], 43/225)
            self.assertLess(branches["max_reduced_residual"], 1e-10)
            self.assertTrue(any(r["max_real_eigenvalue"] < 0 for r in branches["travelling"]))
            if h == 0:
                self.assertAlmostEqual(branches["critical_gamma"], 43/225)
                self.assertAlmostEqual(branches["phi1_im"], 0.0)
            else:
                self.assertGreater(abs(branches["phi1_im"]), 0)
                self.assertTrue(any(abs(math.sin(r["phase_sum"])) > 1e-3 for r in branches["travelling"]))

    def test_kernel_gain_and_dynamic_decay(self):
        peak = loc.norm_bound()
        self.assertAlmostEqual(peak["peak_symbol"], 0.7780667471)
        self.assertGreater(peak["decay_margin"], 0.11)
        for args in loc.PANELS:
            row = loc.nicks_run(args, 32, horizon=8)
            self.assertLess(row["final_energy"], row["energy_upper_bound"])
            self.assertLess(row["max_energy_derivative_defect"], 1e-11)
            self.assertIsNone(row["sustained_phase_speed"])

    def test_analytic_phase_velocity(self):
        t = np.linspace(0, 2, 31)
        k = 1.3
        self.assertAlmostEqual(loc.phase_speed(t, np.exp(-2j*t), k), 2/k)
        self.assertIsNone(loc.phase_speed(t, 1e-12*np.exp(-2j*t), k))

    def test_localized_symmetric_control(self):
        p = loc.TABLE[0]
        odd = loc.additive(p, dx=0.05, m=1, alpha=0.5)
        clipped = loc.additive(p, dx=0.05)
        self.assertLess(odd["orthogonal_rms"], 1e-11)
        self.assertGreater(clipped["orthogonal_rms"], 1e-6)
        self.assertLess(clipped["fixed_point_defect"], 1e-8)
        self.assertEqual(len(loc.TABLE), 4)

    def test_tabulated_gain_is_checked_with_actual_slope(self):
        odd = loc.figure8_control()
        self.assertAlmostEqual(odd["mu"]/odd["equation_mu0"], 0.99)
        self.assertTrue(odd["converged"])
        self.assertLess(odd["orthogonal_rms"],1e-10)
        last = loc.additive(loc.TABLE[-1],dx=0.05)
        self.assertFalse(last["contraction"])
        self.assertAlmostEqual(last["equation_mu0"],0.4)

    def test_figure10_analytic_and_sampled_dc_are_distinct(self):
        row = loc.nicks_run(loc.PANELS[3],64,horizon=1,multiplier="sampled")
        self.assertGreater(abs(row["dc"]),0.1)
        self.assertIsNone(row["energy_upper_bound"])


if __name__ == "__main__":
    unittest.main()
