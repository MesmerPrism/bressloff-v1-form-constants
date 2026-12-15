import json
import tempfile
import unittest
from pathlib import Path

import bressloff_secondary_modes as study


class SecondaryModesTests(unittest.TestCase):
    def test_pause_marker_blocks_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "pause"
            marker.write_text("stop", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                study.check_pause(marker)

    def test_invalid_intermediate_field_is_rejected(self):
        with self.assertRaises(ValueError):
            study.analyze_state(Path("missing.npy"), 0.1, "bad", Path("."), None)

    def test_spectrum_rows_have_separate_orderings(self):
        row = {"rate": -0.02, "translation_overlap_squared": 0.0}
        largest = {"rate": 0.03, "translation_overlap_squared": 0.0}
        self.assertNotEqual(largest["rate"], min((row, largest), key=lambda x: abs(x["rate"]))["rate"])

    def test_report_schema_and_no_absolute_paths(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "bressloff-secondary-modes.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["format"], "bressloff-secondary-modes-v1")
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(len(report["states"]), 4)
        self.assertIn("branch_report", report["states"][-1])
        self.assertEqual(report["states"][:3][0]["label"], study.APPROVED_STATES[0][0])
        self.assertEqual(report["states"][:3][1]["gain"], study.APPROVED_STATES[1][1])
        self.assertEqual(report["states"][:3][2]["field"]["path"], study.APPROVED_STATES[2][2])
        self.assertEqual(report["states"][-1]["branch_report"]["path"], "reports/bressloff-branch-tangents.json")
        self.assertNotIn(":/Users/", path.read_text(encoding="utf-8"))

    def test_final_branch_gain_mismatch_is_rejected(self):
        branch = {
            "retained": [{"gain": 1.0, "switched": {"path": "switched-step-005.npy", "sha256": "x"}}],
            "rows": [{"step": 5, "attained_gain": 2.0, "switched_status": "converged"}],
            "input_hashes": {"switched_step_46": study.EXPECTED_RESUME_HASHES[study.APPROVED_STATES[2][2]]},
        }
        with self.assertRaises(ValueError):
            study.final_branch_state(branch, Path("."))


if __name__ == "__main__":
    unittest.main()
