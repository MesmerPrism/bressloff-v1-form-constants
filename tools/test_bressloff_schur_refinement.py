import json
import unittest
from pathlib import Path

import numpy as np

from bressloff_angular_rate import SHIFT
from bressloff_schur_refinement import (
    build_report,
    progress_status,
    same_bound,
    stationary_defects,
    validate_source,
)


class SchurRefinementTests(unittest.TestCase):
    def test_validate_source_requires_canonical_cross_budget_field(self):
        source = np.ones((243, 243, 96), dtype=float)
        with self.assertRaises(ValueError):
            validate_source(source, "not-the-canonical-hash")

    def test_progress_status_reports_n21_column_budget(self):
        text = progress_status("weak", 15, 882)
        self.assertIn("phase=weak", text)
        self.assertIn("columns=15/882", text)

    def test_report_preserves_parent_contract_and_explicit_limits(self):
        report = build_report(
            initial_sha256="initial",
            corrected_sha256="corrected",
            field_path="corrected-n21-5n.npy",
            field_shape=(21, 21, 96),
            correction_rows=[],
            defects={"5": {"max": 1e-13, "rms": 1e-14, "finite": True},
                     "7": {"max": 2e-13, "rms": 2e-14, "finite": True}},
            sectors={"zero": {"eigenvalues": [0.0]}, "weak": {"eigenvalues": [1.0]}},
            order=134,
        )
        self.assertEqual(report["format"], "bressloff-schur-spectrum-v1")
        self.assertEqual(report["field"]["shape"], [21, 21, 96])
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertFalse(report["stability_claim_allowed"])
        self.assertTrue(any("not physical growth rates" in item for item in report["limits"]))
        self.assertEqual(report["operator"]["shift"], list(SHIFT))

    def test_stationary_defects_reject_nonstationary_field(self):
        with self.assertRaises(ArithmeticError):
            stationary_defects(np.ones((21, 21, 96)), tolerance=1e-12)

    def test_complement_recheck_ignores_only_additional_measurements(self):
        bound = {"coercivity": .074, "slope_range": [.64, 1.01]}
        measured = dict(bound, max_residual=1e-14)
        self.assertTrue(same_bound(measured, bound))
        self.assertFalse(same_bound(bound, measured))
        self.assertFalse(same_bound(measured, dict(bound, coercivity=.073)))
        self.assertFalse(same_bound(measured, dict(bound, coercivity=np.nan)))


if __name__ == "__main__":
    unittest.main()
