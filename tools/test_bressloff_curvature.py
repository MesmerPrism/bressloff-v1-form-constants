import json
from pathlib import Path
import unittest

import bressloff_curvature as curv
from bressloff_emergence import lateral, setup, wave
import numpy as np


class CurvatureTest(unittest.TestCase):
    def test_derivatives_include_q_scale_angular_spread_and_mixed_factor(self):
        c = setup("even", 120, n=9, m=24, kernel="finite")
        first, second = curv.derivatives(c)
        i, j = 1, -2
        x, y = wave(c, i, j)
        e = np.array([.6, .8])
        h = 1.e-4

        def at(t):
            dx, dy = e*t*c["critical_q"]
            return lateral("even", 24, x+dx, y+dy)

        grad = e @ first[:, i, j]
        quadratic = np.array([.36, .48, .64]) @ second[:, i, j]
        np.testing.assert_allclose(grad, (at(h)-at(-h))/(2*h), atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(quadratic, (at(h)-2*at(0)+at(-h))/(2*h*h),
                                   atol=1.e-8, rtol=0.)

    def test_continuous_maximum_and_sign_intervals(self):
        # A symmetric pencil with eigenvalues -1 +/- 2 sin(2 theta).
        pencil = np.array([-np.eye(2), [[0., 4.], [4., 0.]], -np.eye(2)])
        self.assertAlmostEqual(curv.rates(pencil, 30)[0], np.sqrt(3)-1.)
        survey = curv.directions(pencil)
        self.assertAlmostEqual(survey["maximum"], 1.)
        np.testing.assert_allclose(survey["maxima_deg"], [45., 135.], atol=1.e-5)
        np.testing.assert_allclose(survey["growing_deg"], [[15., 75.], [105., 165.]], atol=1.e-7)

    def test_axial_maximum_and_strict_decay(self):
        pencil = np.array([np.diag([.25, -2.]), np.zeros((2, 2)), np.diag([-.75, -2.])])
        survey = curv.directions(pencil)
        np.testing.assert_allclose(survey["maxima_deg"], [0.], atol=1.e-5)
        np.testing.assert_allclose(survey["growing_deg"], [[0., 30.], [150., 180.]], atol=1.e-7)
        pencil[0, 0, 0] = -.25
        self.assertEqual(curv.directions(pencil)["growing_deg"], [])

    def test_find_narrow_arc_without_angular_sampling(self):
        # Local maximum between neighboring tenths of a degree.
        pencil = np.array([np.diag([-1., -1.]), [[0., 2.], [2., 0.]],
                           np.diag([-.996, -.996])])
        target = np.hypot(.002, 1.)-.998
        pencil[0] -= (target-1.e-9)*np.eye(2)
        pencil[2] -= (target-1.e-9)*np.eye(2)
        result = curv.directions(pencil)
        self.assertAlmostEqual(result["maximum"], 1.e-9, delta=1.e-12)
        low, high = result["growing_deg"][0]
        self.assertTrue(45. < low < high < 45.1)

    def test_invalid_reflection_rejected(self):
        pencil = np.array([-np.eye(2), [[.01, 4.], [4., 0.]], -np.eye(2)])
        with self.assertRaises(ValueError):
            curv.directions(pencil)

    def test_eliminating_damped_modes_matches_direct_bloch_spectrum(self):
        sheet = curv.Rectangle(.25, 13, 24)
        pencil, diagnostics = curv.curvature(sheet)
        self.assertLess(diagnostics["translation_residual"], 1.e-10)
        self.assertLess(diagnostics["corrector_residual"], 1.e-10)
        self.assertGreater(curv.rates(pencil, 30)[0], 0.)
        self.assertLess(curv.rates(pencil, 30)[1], 0.)
        check = curv.validate(sheet, pencil, 30., 2048)
        self.assertLess(check["absolute_error"], 1.e-5)
        # (2,1) lies at 30 degrees and has normalized length sqrt(3)/D.
        tiled = curv.Sector(sheet, 384, 2, 1).leading()[0]
        shift = np.sqrt(3)/384
        direct = curv.validate(sheet, pencil, 30., 1/shift)
        self.assertAlmostEqual(direct["observed"][0]*shift**2, tiled, delta=1.e-12)

    def test_report_contains_both_grids_and_step_refinements(self):
        path = Path(__file__).resolve().parents[1]/"reports"/"bressloff-curvature.json"
        data = json.loads(path.read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        rows = {(r["ratio"], r["n"]): r for r in data["rows"]}
        for ratio in (.25, .5):
            a, b = rows[ratio, 17], rows[ratio, 19]
            self.assertEqual((a["m"], b["m"]), (24, 48))
            self.assertAlmostEqual(a["maximum"], b["maximum"], delta=1.e-5)
            np.testing.assert_allclose(a["maxima_deg"], b["maxima_deg"], atol=.001, rtol=0.)
            np.testing.assert_allclose(a["growing_deg"], b["growing_deg"], atol=.01, rtol=0.)
            for row in (a, b):
                self.assertGreater(row["at_30"][0], 0.)
                self.assertGreater(row["maximum"], row["at_30"][0])
                self.assertLess(row["lower_branch_bound"], 0.)
                self.assertLess(row["reflection_error"], 1.e-9)
                self.assertGreater(len(row["checks"]), 1)
                for check in row["checks"]:
                    steps = check["steps"]
                    self.assertLess(steps[-1]["absolute_error"], steps[0]["absolute_error"])
                    self.assertLess(check["extrapolation_error"], 1.e-5)
