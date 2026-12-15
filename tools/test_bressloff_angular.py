import json
from pathlib import Path
import unittest

import bressloff_angular as angular
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class AngularTest(unittest.TestCase):
    def test_uniform_slope_maximum_and_first_zero(self):
        # A scalar kernel with row sum 1 and largest eigenvalue 4.
        vals = np.array([1., 4., 4., 1., 1., 1., 1., 1., 1.])[:, None]
        result = angular.uniform(np.zeros((1, 1)), vals, 1., 3)
        self.assertAlmostEqual(result["maximum_rate"], .113858171044295, places=12)
        u = result["state"]
        y = (1+np.tanh(u))/2
        self.assertLess(u, .64)
        self.assertAlmostEqual(result["critical_mu"]*y, u)
        self.assertAlmostEqual(result["critical_mu"]*4*2*y*(1-y), 1.)

    def test_no_crossing_and_nonuniform_rejection(self):
        result = angular.uniform(np.zeros((2, 2)), np.ones((9, 2)), 1., 3)
        self.assertIsNone(result["critical_mu"])
        self.assertAlmostEqual(result["maximum_rate"], -.721535457238926, places=12)
        vals = np.ones((9, 2))
        vals[0, 0] = 2.
        with self.assertRaises(ValueError):
            angular.uniform(np.zeros((2, 2)), vals, 1., 3)

    def test_recover_rust_reference_points(self):
        def report(name):
            return json.loads((ROOT/"reports"/f"bressloff-{name}.json").read_bytes())

        data = report("angular")
        self.assertFalse(data["calibration_claim_allowed"])
        rows = {(r["n"], r["m"]): r for r in data["rows"]}
        for n in (24, 32, 48, 64):
            for m in (8, 12, 16, 24):
                self.assertIn((n, m), rows)
                row = rows[n, m]
                self.assertAlmostEqual(row["full"]["rate"], 0., places=8)
                if m == 24 and n in (24, 32):
                    self.assertGreater(row["full_at_crossing"]["rate"], .02)
                    self.assertLess(row["full"]["critical_mu"], row["sampled"]["critical_mu"])
                    self.assertEqual(max(map(abs, row["full"]["mode"])), n//2)
                else:
                    self.assertAlmostEqual(row["full"]["critical_mu"], row["sampled"]["critical_mu"],
                                           places=8)
        for old in report("stencil")["rows"]:
            row = rows[old["n"], old["m"]]
            self.assertAlmostEqual(row["sampled"]["critical_mu"], old["critical_mu"], places=8)
        ref = report("sampling")
        for old in ref["rows"]:
            row = rows[old["n"], 12]
            self.assertAlmostEqual(row["balanced"]["critical_mu"],
                                   old["balanced"]["critical_mu"], places=8)
        refs = {r["m"]: r["integral"] for r in data["references"]}
        fixed = {r["m"]: r["fixed_subtraction"] for r in data["references"]}
        self.assertAlmostEqual(refs[12]["critical_mu"], ref["integral"]["critical_mu"], places=8)
        self.assertAlmostEqual(refs[12]["critical_mu"], fixed[12]["critical_mu"])
        for m in (16, 24):
            self.assertLess(refs[m]["maximum_rate"], 0.)
            self.assertIsNone(refs[m]["critical_mu"])
            self.assertAlmostEqual(fixed[m]["row_sum"]-refs[m]["row_sum"], 1/m-1/12)
            self.assertGreater(fixed[m]["maximum_rate"], 0.)
