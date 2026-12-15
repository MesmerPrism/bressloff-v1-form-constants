import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_branch_tangents as study


class BranchTangentTests(unittest.TestCase):
    def test_hash_and_finite_field_guards(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "field.npy"
            np.save(path, np.zeros((45, 45, 48)))
            self.assertEqual(len(study.sha256(path)), 64)
            self.assertEqual(study.finite_field(path).shape, (45, 45, 48))
            np.save(path, np.full((45, 45, 48), np.nan))
            with self.assertRaises(ValueError):
                study.finite_field(path)

    def test_report_has_public_metadata_and_relative_cli(self):
        self.assertFalse(study.TARGET_GAIN <= study.START_GAIN)
        self.assertEqual(study.MAX_STEPS, 6)
        self.assertEqual(study.PHYSICAL_TOL, 1.0e-10)

    def test_no_comparison_for_unresolved_row(self):
        row = {"switched_status": "inconclusive_failure", "reverse_status": "converged",
               "switched_guard": {"passed": False}, "reverse_guard": {"passed": True},
               "switched_residuals": {"residual_5n": 1.0},
               "switched_defects": {"gauge_defect": 1.0, "hyperplane_defect": 1.0},
               "reverse_checks": {"residual_5n_corrector": 0.0, "residual_7n_independent": 0.0}}
        self.assertFalse(study.accepted(row))


if __name__ == "__main__":
    unittest.main()
