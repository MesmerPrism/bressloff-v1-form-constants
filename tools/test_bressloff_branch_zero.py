import json
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_branch_zero as study


class BranchZeroTests(unittest.TestCase):
    def test_wrapped_phase_gap_uses_invariant_phase(self):
        self.assertAlmostEqual(study.wrapped_phase_gap(3.13, -3.13), -0.023185307179586445)

    def test_zero_candidate_requires_opposite_slope_signs(self):
        row = study.zero_candidate([0.0, 1.0, 2.0], [4.0, 2.0, 4.0])
        self.assertEqual(row["status"], "bracketed_minimum")
        self.assertAlmostEqual(row["gain"], 1.0)
        self.assertLess(row["left_slope"], 0.0)
        self.assertGreater(row["right_slope"], 0.0)
        self.assertAlmostEqual(row["quadratic_vertex"], 1.0)

    def test_zero_candidate_rejects_monotone_data(self):
        row = study.zero_candidate([0.0, 1.0, 2.0], [4.0, 3.0, 2.0])
        self.assertEqual(row["status"], "no_bracket")
        self.assertFalse(row["bracketed"])
        self.assertEqual(row["reason"], "slopes_are_not_opposite")

    def test_archived_bracket_check_requires_interval_overlap(self):
        self.assertTrue(study.brackets_consistent({"lower": 1.0, "upper": 2.0},
                                                   {"lower": 1.5, "upper": 2.5}))
        self.assertFalse(study.brackets_consistent({"lower": 1.0, "upper": 1.2},
                                                    {"lower": 1.3, "upper": 1.4}))

    def test_removed_rate_classifier_cannot_be_used_for_translation_nulls(self):
        self.assertFalse(hasattr(study, "classify_rate"))

    def test_seed_loader_rejects_wrong_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seed.npy"
            np.save(path, np.zeros((3, 3), dtype=np.float64), allow_pickle=False)
            with self.assertRaises(ValueError):
                study.load_seed(path, (3, 3, 48))

    def test_verified_seed_entries_reject_wrong_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for gain in study.SOURCE_GAINS:
                fields = {}
                for side in ("positive", "switched"):
                    name = f"{gain:.5f}-{side}.npy"
                    path = root / name
                    np.save(path, np.zeros((45, 45, 72), dtype=np.float64), allow_pickle=False)
                    fields[side] = {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "shape": [45, 45, 72]}
                rows.append({"gain": gain, "n": 45, "m": 72, "fields": fields})
            report = root / "validated.json"
            report.write_text(json.dumps({"rows": rows}), encoding="utf-8")
            rows[0]["fields"]["positive"]["sha256"] = "0" * 64
            report.write_text(json.dumps({"rows": rows}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                study.verified_seed_entries(report, root)

    def test_verified_seed_entries_reject_missing_n45_m72_row(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "validated.json"
            report.write_text(json.dumps({"rows": [{"gain": study.SOURCE_GAINS[0], "n": 37, "m": 72}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing N45/M72 row"):
                study.verified_seed_entries(report, Path(directory))

    def test_branch_switch_schema_marks_seed_trial_without_field(self):
        record = study.branch_switch_record("inconclusive_failure", 12, {"residual_5n": 1.0}, 2.0)
        self.assertFalse(record["field_retained"])
        self.assertIn("checks", record)
        self.assertIn("translation_gauge_residual", record)
        self.assertEqual(record["interpretation"], "midpoint seed trial only; no Jacobian-zero or branch-connection claim")

    def test_narrow_bound_metadata_distinguishes_disjoint_estimates(self):
        result = study.narrow_bound_comparison({"lower": 2.0, "upper": 3.0}, {"lower": 1.0, "upper": 1.5})
        self.assertTrue(result["narrow_bounds_disjoint"])
        self.assertEqual(result["comparison_scope"], "new narrow optimized upper estimates")

    def test_report_metadata_is_public_safe(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "bressloff-branch-zero.json"
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(report["calibration_claim_allowed"])
            self.assertFalse(report["stability_claim_allowed"])
            self.assertNotRegex(path.read_text(encoding="utf-8"), r"(?i)[a-z]:[\\/](?:Users|Work)[\\/]")


if __name__ == "__main__":
    unittest.main()
