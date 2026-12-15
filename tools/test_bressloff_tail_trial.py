import unittest

import numpy as np

import bressloff_tail_trial as trial


class TailTrialTests(unittest.TestCase):
    def test_majorant_uses_tau_floor_and_preserves_excess(self):
        diagonal = np.array([[[0.1, 0.4], [0.7, 0.2]]])
        result = trial.majorant_diagonal(diagonal, 0.3)
        np.testing.assert_allclose(result, [[[0.3, 0.4], [0.7, 0.3]]])

    def test_direct_products_match_dense_quadratic_form(self):
        rng = np.random.default_rng(4)
        slope = 0.8 + rng.random((3, 3, 2))
        local = np.array([[0.7, -0.1], [-0.1, 0.2]])
        diagonal = rng.random((3, 3, 2))
        basis = [rng.standard_normal((3, 3, 2)) for _ in range(2)]
        matrices = trial.trial_matrices(
            slope, basis, local, diagonal, mu=0.91, tau=0.25,
            retained_cutoff=1, shell_cutoff=1,
        )
        dense = trial.dense_trial_check(
            slope, basis, local, diagonal, mu=0.91, tau=0.25,
            retained_cutoff=1,
        )
        np.testing.assert_allclose(matrices["actual_q"], dense["actual_q"], atol=1e-12)
        np.testing.assert_allclose(matrices["major_q"], dense["major_q"], atol=1e-12)

    def test_generalized_minimum_reports_translation_combination(self):
        gram = np.array([[2.0, 0.2], [0.2, 1.0]])
        qform = np.array([[1.0, 0.0], [0.0, -0.5]])
        result = trial.generalized_diagnostic(gram, qform)
        self.assertLess(result["minimum"], 0.0)
        self.assertEqual(len(result["combination"]), 2)
        self.assertLess(result["residual"], 1e-12)


if __name__ == "__main__":
    unittest.main()
