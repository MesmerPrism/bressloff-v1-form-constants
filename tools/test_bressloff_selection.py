"""Source-convention and Galerkin checks on Bressloff branch selection."""
import unittest
from pathlib import Path
import tempfile
import numpy as np

from bressloff_selection import local, solve, moments, weak, fifth, stability, report


class BranchTests(unittest.TestCase):
    def test_literal_normalization(self):
        w = local("finite", 16)
        self.assertAlmostEqual(w[1]-w[3], .15947677587, places=9)
        self.assertEqual(int(w.argmax()), 1)

    def test_sign_with_independent_differencing(self):
        for parity in ("even", "odd"):
            row = weak(parity, "finite")
            self.assertLess(row["predicted_slope"], 0.)
            self.assertAlmostEqual(row["predicted_slope"], row["numerical_slope"], places=8)

    def test_moments_at_zero_lateral_weight(self):
        for parity in ("even", "odd"):
            row = moments(np.array([0., 1., 0.]), parity)
            self.assertAlmostEqual(row["gamma0"], 3/8)
            self.assertAlmostEqual(row["square_gap"], 3/8)
            self.assertAlmostEqual(row["hex_gap"], 0.)
            self.assertAlmostEqual(row["quadratic"], 0.)

    def test_spectral_convergence_and_signs(self):
        for parity in ("even", "odd"):
            coarse, fine = [solve(parity, "finite", n) for n in (16, 32)]
            for key in ("gamma0", "hex_gap", "square_gap", "quadratic"):
                self.assertAlmostEqual(coarse[key], fine[key], places=9)
            self.assertGreater(fine["square_gap"], 0.)
            self.assertLess(fine["hex_gap"], 0.)
            self.assertGreater(fine["parity_margin"], 0.)
            if parity == "even":
                self.assertGreater(fine["quadratic"], .001)
            else:
                self.assertAlmostEqual(fine["quadratic"], 0.)

    def test_fifth_order_against_prior_projector(self):
        from bressloff_refine_branch import onset
        ref = onset(48)
        test = fifth("preset", 24)
        for key in ("eta_direct", "eta_mediated", "eta"):
            np.testing.assert_allclose(test[key], ref[key], rtol=2.e-5)

    def test_jacobian(self):
        for parity in ("even", "odd"):
            row = stability(solve(parity, "finite", 16), .002)
            self.assertEqual(row["square"]["unstable"], 1)
            self.assertEqual(row["square_roll"]["unstable"], 0)
            self.assertGreater(row["hex_roll"]["unstable"], 0)
            self.assertEqual(row["zero_hexagon"]["unstable"], 0)
            self.assertGreater(row["other_phase"]["unstable"], 0)

    def test_quadratic_reversal_and_positive_control(self):
        fixed = solve("even", "finite", 16)
        switched = stability(fixed, .002, sign=-1)
        self.assertEqual(switched["other_phase"]["unstable"], 0)
        self.assertGreater(switched["zero_hexagon"]["unstable"], 0)
        self.assertFalse(switched["positive_roll_exchange"])
        control = dict(kernel="constant", parity="even", gamma0=1., gamma_hex=1.,
                       gamma_square=1., hex_gap=1., quadratic=.01)
        self.assertGreater(stability(control, .00005)["hex_roll"]["unstable"], 0)
        self.assertEqual(stability(control, .0002)["hex_roll"]["unstable"], 0)
        self.assertGreater(stability(control, .0006)["zero_hexagon"]["unstable"], 0)

    def test_kernel_rescaling(self):
        c = np.array([.04, 1., .07, .008])
        a = moments(c, "even")
        b = moments(2.*c, "even")
        self.assertAlmostEqual(b["hex_gap"], 16.*a["hex_gap"])
        self.assertAlmostEqual(b["quadratic"], 8.*a["quadratic"])

    def test_sweep_without_panel_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            data = report(Path(folder)/"absent.json")
        self.assertEqual(data["panel_transfer"]["status"], "unavailable")
        self.assertFalse(data["calibration_claim_allowed"])
        for study in data["studies"]:
            for sector in study["sectors"]:
                for row in sector["ratio_sweep"]:
                    self.assertGreater(row["parity_margin"], 0.)
                    self.assertLess(row["hex_gap"], 0.)
                    self.assertGreater(row["square_gap"], 0.)
                if sector["parity"] == "odd":
                    a, b = sector["conditional_tanh"][-2:]
                    self.assertAlmostEqual(a["eta"], b["eta"], places=8)
                    self.assertGreater(b["eta"], 0.)
