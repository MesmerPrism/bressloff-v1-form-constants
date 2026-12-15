import unittest

import numpy as np

import bressloff_switched_eigenpair as study


class SwitchedEigenpairTests(unittest.TestCase):
    def test_identity_is_subtracted_once(self):
        from pathlib import Path
        import json
        report = Path(__file__).resolve().parents[1]/"reports/bressloff-switched-eigenpair.json"
        pairs = json.loads(report.read_bytes())["eigenpairs"]
        for key in ("three_n","five_n"):
            pair = pairs[key]
            rate = pair["arpack_eigenvalue_of_J_plus_I"][0] - 1.
            self.assertAlmostEqual(rate, pair["rate_after_one_identity_subtraction"], places=14)
            self.assertLess(abs(rate - pair["finite_difference_rayleigh"]), 2e-10)

    def test_factors_and_budget_are_bounded(self):
        self.assertEqual(study.FACTORS, (3, 5))
        self.assertEqual(study.MAXITER, 220)
        self.assertEqual(study.ARPACK_TOL, 1.e-10)

    def test_metric_normalization_rejects_nonpositive_metric(self):
        class Bad:
            def lift(self, x): return x
            def project(self, x): return x
        with self.assertRaises(ArithmeticError):
            study.metric_norm(Bad(), np.array([-1.]), np.array([1.]), (1,))


if __name__ == "__main__":
    unittest.main()
