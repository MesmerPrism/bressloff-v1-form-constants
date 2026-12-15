import unittest
from unittest.mock import patch

import numpy as np

import bressloff_odd_compare as study


class OddCompareTests(unittest.TestCase):
    def test_fourier_normalization_is_explicit(self):
        h = type("H", (), {"waves": np.eye(3, dtype=complex), "mode": (1, 1, 3)})()
        u = np.array([[[2., 3., 5.]]])
        np.testing.assert_allclose(study.amplitudes(h, u), [2/3, 1., 5/3])

    def test_sorted_magnitude_bound_is_permutation_invariant(self):
        left = np.array([3+0j, 1+0j, 2+0j])
        right = np.array([2+0j, 3+0j, 1+0j])
        self.assertAlmostEqual(study.magnitude_lower_bound(np.sort(left), np.sort(right), 2.), 0.)
        self.assertGreater(study.magnitude_lower_bound(np.sort([4., 1., 2.]), np.sort(right), 2.), 0.)

    def test_invariant_phase_uses_triad_product(self):
        values = np.array([-.2+0j, .1+.03j, .1-.03j])
        self.assertAlmostEqual(study.invariant_phase(values), np.angle(np.prod(values)))

    def test_report_declares_failure_as_unresolved_not_exclusion(self):
        report = study.assemble([])
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertIn("not branch exclusion", report["limits"][-1])

    def test_connection_index_is_level_index_not_enumeration(self):
        self.assertEqual(study.connection.LEVELS.index(.10), 0)
        self.assertEqual(study.connection.LEVELS.index(.08), 3)
        self.assertEqual(study.connection.LEVELS.index(.06), 5)

    def test_branch_guard_rejects_roll_like_trial(self):
        # An algebraically converged roll must stop the continuation immediately.
        trial = {"field": np.ones(3), "status": "converged"}
        with patch.object(study, "fixed_gain_correct", return_value=trial), \
                patch.object(study, "amplitudes", return_value=np.array([.24, 1.e-16, 1.e-16])):
            final, history = study.gain_path(None, None, .083917, .10)
        self.assertEqual(len(history),1)
        self.assertEqual(final["status"],"branch_identity_failure")
        self.assertEqual(history[0]["status"],final["status"])


if __name__ == "__main__":
    unittest.main()
