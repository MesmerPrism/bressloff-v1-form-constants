import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_branch_minimum as study


class BranchMinimumTests(unittest.TestCase):
    def test_gain_order_and_quadratic_proposal(self):
        self.assertEqual(study.GAINS[0] < study.GAINS[1] < study.GAINS[2], True)
        result = study.quadratic_proposal(study.GAINS, [3.0, 1.0, 2.0])
        self.assertIsNotNone(result["proposal_gain"])
        self.assertIn("proposal only", result["reason"])
        self.assertEqual(study.REFINEMENT_GAINS, (0.01030, 0.01032, 0.01034, 0.010598462449676424, 0.011553728575541886))

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            study.checked_field(Path("missing.npy"), "0" * 64)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.npy"
            np.save(path, np.full((31, 31, 48), np.nan), allow_pickle=False)
            with self.assertRaises(ValueError):
                study.checked_field(path, study.sha256(path))

    def test_report_contract_if_generated(self):
        path = Path(__file__).parents[1] / "reports" / "bressloff-branch-minimum.json"
        if not path.exists():
            self.skipTest("generated report not present")
        report = json.loads(path.read_text())
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual([row["label"] for row in report["rows"]], list(study.LABELS))
        self.assertEqual([row["gain"] for row in report["rows"]], list(study.GAINS))
        for row in report["rows"]:
            for grid in ("n37", "n45"):
                self.assertEqual(row[grid]["orbit_distance_1024"]["symmetry_count"], 12)
                self.assertTrue(all(row[grid]["guards"].values()))
                for side in ("positive", "switched"):
                    field = row[grid]["fields"][side]
                    self.assertEqual(len(field["sha256"]), 64)
                    self.assertEqual(field["shape"], [int(grid[1:]), int(grid[1:]), 48])
        if "refinement" in report:
            self.assertEqual([row["gain"] for row in report["refinement"]["rows"]], list(study.REFINEMENT_GAINS))
            for row in report["refinement"]["rows"]:
                self.assertEqual(row["seed_identity"], "verified original alpha8 N31 pair")
                for grid in ("n37", "n45"):
                    self.assertTrue(all(row[grid]["guards"].values()))
                    self.assertEqual(row[grid]["orbit_distance_1024"]["symmetry_count"], 12)
                    for side in ("positive", "switched"):
                        field = row[grid]["fields"][side]
                        self.assertEqual(len(field["sha256"]), 64)
                        self.assertEqual(field["shape"], [int(grid[1:]), int(grid[1:]), 48])


if __name__ == "__main__":
    unittest.main()
