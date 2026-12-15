"""Numerical checks for the local Rule continuation report."""
import json
import unittest

import numpy as np
from scipy.optimize import root

from rule_continuation import ROOT, Pair, follow, correct, radius
from rule_continuation_grid import spectrum, modes, boundaries


class TestPair(unittest.TestCase):
    def test_map_derivative(self):
        pair = Pair(cycles=1, swap=True, tol=2.e-11)
        z = np.array([.22, .21, .19, .2, .65])
        f, jac, _ = pair.evaluate(z)
        h = 2.e-6
        numeric = np.stack([(pair.evaluate(z + d)[0] - pair.evaluate(z - d)[0]) / (2*h)
                            for d in np.eye(5)*h], axis=1)
        np.testing.assert_allclose(jac, numeric, atol=1e-6)

    def test_pseudo_arclength_follows_a_fold(self):
        class Fold:
            def evaluate(self, z):
                x, p = z
                return np.array([p-x*x]), np.array([[-2*x, 1.]]), {}
        model = Fold()
        seed = correct(model, np.array([-1., 1.1]), np.array([1., 0.]))
        path, reason = follow(model, seed, -1, .08, 60, lambda z, row, prev: z[0] > .8)
        x, p = np.array([entry[0] for entry in path]).T
        self.assertTrue(x[-1] > .8)
        np.testing.assert_allclose(x**2, p, atol=1e-8)
        self.assertTrue((np.diff(p) < 0.).any() and (np.diff(p) > 0.).any())

    def test_unstable_symmetric_solution(self):
        pair = Pair(cycles=1, symmetric=True)
        z = np.array([.2, .2, .65])
        state = root(lambda u: pair.evaluate(np.r_[u, .65])[0], z[:2]).x
        f, _, row = pair.evaluate(np.r_[state, .65])
        self.assertLess(max(abs(f)), 1.e-8)
        self.assertGreater(row["radius"], 1.)
        self.assertLess(row["symmetric_radius"], 1.)
        self.assertGreater(row["antisymmetric_radius"], 1.)


class TestGrid(unittest.TestCase):
    def test_modes(self):
        for n, dim in [(64, 2), (100, 1)]:
            gains, indices, bound = modes(n, dim)
            np.testing.assert_allclose(gains[0], np.ones(2))
            self.assertEqual(indices[1], 1)
            self.assertLess(bound, 1.)
            self.assertAlmostEqual(gains[1, 0], np.exp(-(2*np.pi/n)**2), places=11)

    def test_grid_closes_and_converges(self):
        t = np.array([55., 85., 120.])
        a = np.array([.8, .8, .8])
        gains, _, _ = modes(64, 2)
        r, _, err = spectrum(t, a, gains, 256)
        coarse, _, _ = spectrum(t, a, gains, 128)
        self.assertLess(err, 1e-9)
        np.testing.assert_allclose(r, coarse, atol=3e-4)
        self.assertEqual((r[:, 1:].max(axis=1) > 1.).tolist(), [True, False, True])

    def test_boundaries_handle_disconnected_intervals(self):
        rows = boundaries([40.], [.2, .4, .6, .8, 1.], np.array([[.9, 1.1, .9, .8, 1.2]]))
        np.testing.assert_allclose([r["amplitude"] for r in rows], [.3, .5, .9])


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT / "reports/rule-continuation.json").read_bytes())

    def test_detached_lobes_and_folds(self):
        branches = self.data["figure7"]["branches"]
        self.assertEqual(len(branches), 6)
        folds = []
        for branch in branches:
            self.assertEqual(branch["endings"], ["endpoint", "endpoint"])
            self.assertEqual(branch["stable_points"]+branch["unstable_points"], len(branch["rows"]))
            self.assertLess(max(r["closure"] for r in branch["rows"]), 1.e-8)
            self.assertLess(max(r["radius_difference"] for r in branch["convergence"]), 1.e-6)
            for turn in branch["turning_points"]:
                if turn["kind"] == "simple_fold":
                    r = turn["refined"]
                    self.assertLess(r["smallest_singular_value"], 1.e-6)
                    self.assertGreater(min(r["next_singular_value"], r["parameter_projection"],
                                           r["curvature_projection"]), 1.e-4)
                    folds.append(r["period_ms"])
        np.testing.assert_allclose(sorted(folds), [35.064, 37.656, 37.936, 38.807, 90.657, 91.354],
                                   atol=.002)

    def test_exchange_monodromy_by_direct_full_cycle(self):
        for b in self.data["figure7"]["branches"]:
            if not b["site_exchange_after_half_cycle"]:
                continue
            row = min(b["rows"], key=lambda r: abs(r["period_ms"]-b["seed_period_ms"]))
            pair = Pair(cycles=b["response_periods"], tol=2.e-10)
            f, jac, _ = pair.evaluate(np.r_[row["state"], row["period_ms"]/100.])
            self.assertLess(max(abs(f)), 1.e-7)
            self.assertAlmostEqual(radius(jac[:, :-1]+np.eye(4)), row["radius"], delta=1.e-6)

    def test_grid_consistency(self):
        self.assertFalse(self.data["calibration_claim_allowed"])
        for name in ("figure3", "figure6"):
            grid = self.data[name]
            r = np.array(grid["spatial_radius"])
            self.assertEqual(r.shape, (len(grid["periods_ms"]), len(grid["amplitudes"])))
            self.assertEqual(int((r > 1.).sum()), grid["spatial_unstable"])
            self.assertEqual(grid["convergence"]["spatial_classification_changes"], 0)
            self.assertEqual(np.count_nonzero(np.diff(r > 1., axis=1)), len(grid["boundaries"]))
            for edge in grid["boundaries"]:
                a, b = edge["refined_bracket"]
                self.assertLess(b-a, 1.e-4)
                self.assertLess(a, edge["amplitude"])
                self.assertLess(edge["amplitude"], b)


if __name__ == "__main__":
    unittest.main()
