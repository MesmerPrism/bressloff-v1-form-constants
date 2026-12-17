import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_midpoint_coercivity as coercivity


class _Padded:
    def __init__(self, n=3, m=2, mu=0.2, bias=0.1):
        self.h = type("H", (), {})()
        self.h.n, self.h.m, self.h.bias = n, m, bias
        self.h.local = np.array([[0.10, 0.02], [0.02, 0.08]])[:m, :m]
        self.h.diag = np.full((n, n, m), -5.0)
        self.h.diag[0, 0, :] = 0.0
        self.mu = mu
        self.p = 3 * n
        self.slope_applications = 0

    def lift(self, value):
        self.slope_applications += 1
        return value

    def project(self, value):
        return value


def _slope(n=3, m=2, nontrivial=False):
    x, y = np.indices((n, n))
    result = np.ones((n, n, m)) * 0.7
    if nontrivial:
        result *= 1.0 + 0.08 * np.cos(2 * np.pi * (x + y) / n)[..., None]
    return result


class CoercivityTests(unittest.TestCase):
    def test_padded_comparison_with_direct_trigonometric_schur_matrix(self):
        # Assemble the complete even operator on the fine grid directly.
        from types import SimpleNamespace
        from bressloff_oversample import Padded
        n, m, p = 5, 2, 15
        h = SimpleNamespace(n=n, m=m, bias=0., c={"critical_mu": 1.},
                            local=np.array([[.80, .12], [.12, .80]]),
                            diag=np.zeros((n, n // 2 + 1, m)))
        h.diag[0, 0] = h.diag[1, 1] = .07
        op = Padded(h, p, 0.)
        x, y = 2*np.pi*np.indices((p, p))/p
        slope = .97 + .01*np.cos(x+y)[..., None] + np.array([-.005, .005])
        # Include every cosine once. Here i>0 includes both signs of j.
        basis, diagonal = [], []
        for i in range(3):
            for j in range(0 if i == 0 else -2, 3):
                spatial = np.cos(i*x + j*y)
                spatial /= np.sqrt(np.mean(spatial**2))
                offset = .07 if (i, j) in [(0, 0), (1, 1)] else 0.
                for k, vector in [(.92, [1., 1.]), (.68, [1., -1.])]:
                    basis.append((spatial[..., None]*vector).ravel())
                    diagonal.append(1-k-offset)
        basis = np.array(basis)
        np.testing.assert_allclose(basis@basis.T/slope.size, np.eye(26), atol=1e-14)
        full = np.diag(diagonal) + (basis*(1-slope.ravel()))@basis.T/slope.size
        ix = np.flatnonzero(np.array(diagonal) < .07)
        iy = np.flatnonzero(np.array(diagonal) >= .07)
        for tau, expected in [(.02, True), (.055, False)]:
            shifted = full - np.eye(26)*tau
            B = shifted[np.ix_(iy, iy)]
            Y = shifted[np.ix_(iy, ix)]
            exact = shifted[np.ix_(ix, ix)] - Y.T@np.linalg.solve(B, Y)
            result = coercivity.schur_lower_test(
                op, slope, cut=.07, tau_list=[tau], residual_steps=2, smin=.95)
            self.assertEqual(result["status"], "ok", result)
            trial = result["trials"][0]
            self.assertEqual(result["critical_dimension"], 2)
            self.assertEqual(trial["passes"], expected)
            self.assertLessEqual(trial["min_eig_A"], np.linalg.eigvalsh(exact)[0]+1e-13)
            self.assertLess(np.linalg.eigvalsh(exact)[0]-trial["min_eig_A"], 1e-5)
            if not expected:
                self.assertIsNone(trial["J_inverse_upper"])

    def test_comparison_requires_positive_semidefinite_correction(self):
        op = _Padded()
        cap = 1/(1-op.h.bias**2)
        bad = np.full((3, 3, 2), np.nextafter(cap, np.inf))
        self.assertEqual(coercivity.schur_lower_test(
            op, bad, cut=1.1, tau_list=[.01])["status"], "rejected")

    def test_constant_slope_matches_dense_even_control(self):
        padded = _Padded()
        slope = _slope()
        got = coercivity.schur_lower_test(padded, slope, cut=1.1, tau_list=[0.01])
        self.assertEqual(got["status"], "ok")
        self.assertEqual(got["dimension"], 10)
        self.assertGreater(got["trials"][0]["min_eig_A"], 0.0)
        self.assertTrue(got["diagnostics"]["dense_control"]["inertia_consistent"])

    def test_nontrivial_spatial_slope_and_off_axis_mode_are_streamed(self):
        padded = _Padded(n=5, m=2)
        got = coercivity.schur_lower_test(
            padded, _slope(5, 2, True), cut=1.1, tau_list=[0.005, 0.02])
        self.assertEqual(got["status"], "ok")
        self.assertGreater(got["complement_dimension"], 0)
        self.assertGreater(got["diagnostics"]["off_axis_modes"], 0)
        self.assertTrue(all("min_eig_A" in row for row in got["trials"]))

    def test_odd_slope_fails_closed(self):
        padded = _Padded()
        bad = _slope()
        bad[1, 0, 0] += 0.01
        got = coercivity.schur_lower_test(padded, bad, tau_list=[0.01])
        self.assertEqual(got["status"], "rejected")
        self.assertIn("inversion", got["reason"])

    def test_singular_trial_fails_closed(self):
        padded = _Padded()
        got = coercivity.schur_lower_test(padded, _slope(), cut=1.1, tau_list=[2.0])
        self.assertEqual(got["status"], "rejected")
        self.assertIn("complement", got["reason"])

    def test_guard_is_called_during_stream(self):
        calls = []
        coercivity.schur_lower_test(_Padded(), _slope(), cut=1.1,
                                    tau_list=[0.01], guard=lambda: calls.append(1))
        self.assertGreater(len(calls), 2)

    def test_optional_residual_correction_matches_dense_control(self):
        padded = _Padded()
        base = coercivity.schur_lower_test(padded, _slope(), cut=1.1,
                                           tau_list=[0.01])
        tight = coercivity.schur_lower_test(padded, _slope(), cut=1.1,
                                            tau_list=[0.01], residual_steps=1,
                                            residual_alpha=0.015)
        self.assertEqual(tight["status"], "ok")
        self.assertEqual(tight["diagnostics"]["residual_steps"], 1)
        self.assertGreaterEqual(tight["trials"][0]["min_eig_A"],
                                base["trials"][0]["min_eig_A"] - 1e-10)
        self.assertTrue(tight["diagnostics"]["dense_control"]["inertia_consistent"])

    def test_interval_mu_and_smin_are_reported(self):
        got = coercivity.schur_lower_test(
            _Padded(), _slope(), cut=1.1, tau_list=[0.01],
            mu_lower=0.1, mu_upper=0.3, smin=0.4)
        self.assertEqual(got["status"], "ok")
        self.assertEqual(got["mu_interval"], [0.1, 0.3])
        self.assertAlmostEqual(got["trials"][0]["smin"], 0.4)
        self.assertAlmostEqual(got["trials"][0]["J_inverse_upper"], 250.0)

    def test_lifted_upper_envelope_is_accepted_with_external_smin(self):
        got = coercivity.schur_lower_test(
            _Padded(), _slope(), slope_upper=_slope(), cut=1.1,
            tau_list=[0.01], smin=0.25)
        self.assertEqual(got["status"], "ok")
        self.assertTrue(got["slope_is_upper_bound"])

    def test_large_complement_has_no_per_mode_slope_applications(self):
        padded = _Padded(n=23, m=2)
        got = coercivity.schur_lower_test(
            padded, _slope(23, 2), cut=1.1, tau_list=[0.01], residual_steps=1)
        self.assertEqual(got["status"], "ok")
        self.assertGreater(got["complement_dimension"], 512)
        self.assertEqual(got["diagnostics"]["residual_correction"][
            "slope_applications_for_residual"], 2)
        self.assertEqual(padded.slope_applications, 4)  # two critical + two residual

    def test_roundtrip_groups_repeated_spatial_modes_and_dc(self):
        modes = np.array([(0, 0), (0, 0), (1, 0), (1, 0)])
        angle = np.array([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
        coordinates = np.array([[1., 2.], [3., 4.], [2., -1.], [5., 2.]])
        field = coercivity._coords_to_field(5, modes, angle, coordinates)
        recovered = coercivity._extract_coords(field, modes, angle, 5)
        np.testing.assert_allclose(recovered, coordinates, atol=1e-12)

    def test_rfft_diagonal_layout_uses_nonnegative_ky_column(self):
        padded = _Padded(n=5, m=2)
        padded.h.diag = np.zeros((5, 3, 2))
        padded.h.diag[:, 2, :] = [0.31, 0.47]
        value = coercivity._diag_at(padded.h.diag, (-1, 2), 2)
        np.testing.assert_allclose(value, [0.31, 0.47])


if __name__ == "__main__":
    unittest.main()
