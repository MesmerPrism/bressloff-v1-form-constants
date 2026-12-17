import importlib.util
import unittest
from pathlib import Path
import numpy as np

SPEC = importlib.util.spec_from_file_location("subject", Path(__file__).with_name("bressloff_even_low_cluster.py"))
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


class LowClusterTests(unittest.TestCase):
    def test_best_permutation_keeps_matrix_margins_and_signed_correlations(self):
        left = [np.array([1., 0.]), np.array([0., 1.]), np.array([1., 1.]), np.array([1., -1.])]
        right = [np.array([0., -1.]), np.array([-1., 0.]), np.array([1., 1.]), np.array([-1., 1.])]
        row = subject.best_permutation(left, right)
        self.assertEqual(row["permutation"], [1, 0, 2, 3])
        self.assertEqual(len(row["overlap_matrix"]), 4)
        self.assertEqual(len(row["assignment_margins"]), 4)
        self.assertAlmostEqual(row["signed_exchange_correlations"][0], -1.)

    def test_low_overlap_rejection_and_preserved_status(self):
        row = subject.best_permutation([np.array([1., 0.]), np.array([0., 1.])],
                                       [np.array([1., 0.]), np.array([1., 0.])])
        self.assertTrue(row["threshold_failures"])
        self.assertTrue(any(value.startswith("low_overlap") for value in row["threshold_failures"]))

    def test_qr_principal_angles_and_report_flags(self):
        values = subject.qr_cosines([np.eye(3)[:, 0], np.eye(3)[:, 1]],
                                    [np.eye(3)[:, 0], np.eye(3)[:, 2]])
        self.assertEqual(len(values), 2)
        self.assertAlmostEqual(values[0], 1.)
        self.assertAlmostEqual(values[1], 0.)
        report = subject.make_report([], [], "cli")
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertFalse(report["stability_claim_allowed"])
        self.assertIn("no exact crossing", report["public_claim_level"])


if __name__ == "__main__":
    unittest.main()
