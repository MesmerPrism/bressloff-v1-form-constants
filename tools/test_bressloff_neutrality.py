import json
import unittest

import numpy as np
import bressloff_neutrality as study


class NeutralityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = study.t.b.Hexagon("even", 9, 24)
        cls.u = .4*np.random.default_rng(42).standard_normal(cls.h.mode.shape)

    def test_interlaced_phases(self):
        for copies in (1, 2, 3):
            f, j = study.phase_mean(self.h, self.u, 13, copies)
            op = study.t.pad.Padded(self.h, 13*copies)
            slope = study.t.b.response(op.lift(self.u), self.h.bias)[1]
            np.testing.assert_allclose(f, op.rhs(self.u), atol=1.e-14, rtol=0.)
            for axis, action in enumerate(j):
                d = study.t.derivative(self.u, axis)
                np.testing.assert_allclose(action, op.derivative(d, slope), atol=2.e-14, rtol=0.)
        with self.assertRaises(ValueError):
            study.phase_mean(self.h, self.u, 13, 0)

    def test_alias_majorant(self):
        # The separable majorant must include off-axis and diagonal aliases.
        k = np.arange(-4, 5)
        grid = k[:, None]+17*np.arange(-30, 31)[None, :]
        decay = np.exp(-.4*np.abs(grid))
        decay[:, 30] = 0.
        nonzero = decay.sum(axis=1)
        origin = np.exp(-.4*np.abs(k))
        aliases = np.outer(nonzero, nonzero)+np.outer(origin, nonzero)+np.outer(nonzero, origin)
        self.assertLessEqual(aliases.max(), study.alias_majorant(17, 4, .4))
        self.assertGreater(study.alias_majorant(17, 4, .4), 0.)

    def test_strip(self):
        x, y = 2*np.pi*np.indices((9, 9))/9
        u = (.1*np.cos(4*x-3*y))[:, :, None]
        row = study.strip(u, .3, .01)
        self.assertAlmostEqual(row["l1"], .1)
        self.assertAlmostEqual(row["imaginary"], .1*np.sinh(7*.3))
        self.assertGreater(row["response"], 1.)
        with self.assertRaises(ValueError):
            study.strip(5*u, .3, .01)

    def test_direction_rank(self):
        x, y = 2*np.pi*np.indices((9, 9))/9
        v = (np.cos(x)+2*np.sin(x+y))[:, :, None]
        sv = study.direction_singular(v)
        np.testing.assert_allclose(sv, np.linalg.svd([[1, 0], [2, 2]], compute_uv=False)/np.sqrt(2),
                                   atol=1.e-13)
        self.assertLess(study.direction_singular(np.cos(x)[:, :, None])[1], 1.e-13)

    def test_strip_controls_quadrature_on_small_field(self):
        x, y = 2*np.pi*np.indices((9, 9))/9
        u = np.repeat((.15*np.cos(4*x-3*y))[:, :, None], self.h.m, axis=2)
        analytic = study.strip(u, .3, self.h.bias)
        a = study.t.pad.Padded(self.h, 23)
        b = study.t.pad.Padded(self.h, 57)
        scale = a.mu*(np.linalg.norm(self.h.local, 2)+abs(self.h.diag).max())
        bound = 9*scale*analytic["response"]*sum(study.alias_majorant(p, 4, .3) for p in (23, 57))
        self.assertLess(study.rms(a.rhs(u)-b.rhs(u)), bound)

    def test_spectral_window_rejects_one_translation(self):
        # A stripe has only one independent generator.
        x, _ = 2*np.pi*np.indices((9, 9))/9
        u = np.repeat(np.cos(x)[:, :, None], self.h.m, axis=2)
        with self.assertRaises(ArithmeticError):
            study.galerkin(self.h, u, 108, np.zeros_like(u))

    def test_archive(self):
        report = json.loads((study.t.b.ROOT/"reports/bressloff-neutrality.json").read_bytes())
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertFalse(report["roundoff_certified"])
        self.assertEqual([r["phases_per_axis"] for r in report["averages"]], [1, 2, 3, 6])
        for r in report["averages"]:
            self.assertLess(r["force_error"], 1.e-13)
            self.assertLess(r["jacobian_error"], 1.e-13)
        first, last = report["averages"][0], report["averages"][-1]
        self.assertGreater(first["generator_relative"], 1.e-8)
        self.assertLess(last["generator_relative"], 1.e-12)
        bound = report["galerkin"]
        self.assertLess(bound["quadrature_rms"], 1.e-17)
        self.assertLess(bound["estimate_radius"], bound["conditional_radius"])
        self.assertLess(bound["conditional_radius"], 2.e-9)
        self.assertEqual(bound["minimum_eigenvalue_count"], 2)
        caps = bound["assumptions"]
        factor = np.cosh(caps["l1_max"]+np.arctanh(report["bias"]))
        expected = (np.sqrt(2)*49*factor*(caps["force_rms_max"]+bound["conditional_quadrature_rms"])
                    /caps["sigma_min"])
        self.assertAlmostEqual(bound["conditional_radius"], expected, delta=1.e-20)

    def test_existence_conditions(self):
        data = json.loads((study.t.b.ROOT/"reports/bressloff-neutrality.json").read_bytes())
        proof = study.existence(data)
        self.assertFalse(proof["gap_certified"])
        self.assertTrue(proof["sufficient_if_assumptions_hold"])
        self.assertLess(proof["contraction"], .027)
        self.assertLess(proof["image_radius"], 4.4e-9)
        self.assertGreater(proof["solution_sigma_min"], .249999)
        self.assertFalse(study.existence(data, gap=1.e-5)["sufficient_if_assumptions_hold"])
        self.assertFalse(study.existence(data, radius=1.e-10)["sufficient_if_assumptions_hold"])
        self.assertFalse(study.existence(data, radius=1.e-3)["sufficient_if_assumptions_hold"])
        self.assertFalse(data["exact_stationary_solution_certified"])
        self.assertAlmostEqual(proof["image_radius"], data["existence"]["image_radius"], delta=1.e-20)

    def test_exact_even_center(self):
        with self.assertRaises(ValueError):
            study.check_center(self.u)
        study.check_center(study.t.b.even(self.u))
