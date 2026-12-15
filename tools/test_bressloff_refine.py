import json
import unittest

from bressloff_refine import (ROOT, SIDE, TAU, basis, contour_model, draw, generate,
                              lattice_response, metrics)
from bressloff_refine_branch import C5, kernel_builder, onset, relax
from scipy.special import ive
import numpy as np


class LatticeTests(unittest.TestCase):
    def test_synthetic_square_recovers_two_layers(self):
        x, y = np.meshgrid(np.arange(18)/18, np.arange(18)/18)
        grid = TAU*np.column_stack((x.ravel(), y.ravel()))
        points = np.vstack([grid, grid+TAU/36])
        a = np.repeat([np.pi/8, 5*np.pi/8], len(grid))
        recovered, angles = generate(contour_model(points, a))
        self.assertEqual(len(recovered), len(points))
        self.assertGreater(lattice_response(recovered, (18, 18)), .999)
        self.assertLess(lattice_response(recovered, (18, 19)), .001)
        self.assertLess(max(abs(np.cos(4*(angles-recovered[:, 1])))), 1e-8)
        mask = draw(recovered, angles)
        self.assertEqual(mask.shape, (SIDE, SIDE))
        self.assertAlmostEqual(metrics(mask, mask)["spectral_cosine"], 1.)
        self.assertAlmostEqual(metrics(mask, mask)["pixel_dice"], 1.)

    def test_reject_incoherent_strokes(self):
        with self.assertRaises(ValueError):
            basis(np.random.default_rng(42).random((1000, 2))*TAU)

    def test_report_contains_only_generated_masks(self):
        report = json.loads((ROOT/"reports/bressloff-refinement.json").read_bytes())
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertIsNone(report["branch"]["primary_paper_coefficient"])
        self.assertEqual(len(report["panels"]), 16)
        import base64
        for row in report["panels"]:
            self.assertEqual(len(base64.b64decode(row["generated_mask"], validate=True)),
                             SIDE**2//8)
            self.assertNotIn("binary_mask", row)
            self.assertTrue(0 < row["refined"]["spectral_cosine"] <= 1.)


class ConditionalBranchTests(unittest.TestCase):
    def test_kernel_against_fourier_coefficients(self):
        phi, kernel = kernel_builder(60, 1.5, .35)
        q = 1.56
        diagonal = np.diag(kernel(q, 1, 0)-kernel(0, 0, 0))/.35
        for n in range(6):
            expected = (-1)**n*(ive(n, q*q/4)-ive(n, 2.25*q*q/4))/2
            self.assertAlmostEqual(np.mean(diagonal*np.cos(2*n*phi)), expected, places=12)

    def test_convergence_and_phase_sign(self):
        a = onset(m=24)
        b = onset(m=48, grid=20)
        self.assertLess(abs(a["eta"]-b["eta"]), 1.e-4)
        self.assertLess(a["cubic_gap"], 0.)
        self.assertGreater(a["eta"], 0.)
        self.assertEqual(a["conditional_selection"], "zero_hexagon")
        self.assertAlmostEqual(a["eta"], a["eta_direct"]+a["eta_mediated"])
        err = [abs(c["eta_estimate"]-a["eta"]) for c in a["finite_amplitude"]]
        self.assertLess(err[2], err[0]/12)
        with self.assertRaises(ValueError):
            onset(m=17)

    def test_nonlinear_relaxation_with_and_without_stress(self):
        a = onset(m=12)
        for extra in (0., 100.):
            expected = a["eta"]-a["eta_direct"]*extra/(4*C5)
            result = relax(m=12, grid=9, radius=.001, saturation=extra)
            self.assertLess(abs(result["eta_estimate"]/expected-1.), .01)
            self.assertLess(result["residual"], 1e-14)
            self.assertEqual(expected > 0., extra == 0.)
