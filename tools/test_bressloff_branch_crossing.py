import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_branch_crossing as study


class BranchCrossingTests(unittest.TestCase):
    def test_selects_first_and_last_retained_fields_by_default(self):
        retained = [
            {"gain": 0.1, "switched": {"path": "switched-step-001.npy"}},
            {"gain": 0.15, "switched": {"path": "switched-step-004.npy"}},
            {"gain": 0.175, "switched": {"path": "switched-step-005.npy"}},
        ]
        chosen = study.select_endpoint_indices(retained)
        self.assertEqual(chosen, (0, 2))

    def test_midpoint_field_is_deterministic_and_hashable(self):
        left = np.zeros((45, 45, 48), dtype=np.float64)
        right = np.ones_like(left)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "midpoint.npy"
            descriptor = study.save_field_descriptor(path, (left + right) / 2.0)
            self.assertEqual(descriptor["shape"], [45, 45, 48])
            self.assertEqual(descriptor["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertAlmostEqual(float(np.load(path, allow_pickle=False).mean()), 0.5)

    def test_overlap_assignment_is_one_to_one(self):
        overlaps = np.array([[0.9, 0.1], [0.2, 0.8]])
        self.assertEqual(study.best_overlap_assignment(overlaps), [0, 1])

    def test_cosines_are_euclidean_and_assignment_is_bijective(self):
        left = np.array([[3.0, 0.0], [0.0, 4.0]])
        right = np.array([[6.0, 0.0], [0.0, -8.0]])
        cosines = study.euclidean_cosine_matrix(left, right)
        self.assertTrue(np.allclose(cosines, [[1.0, 0.0], [0.0, -1.0]]))
        self.assertEqual(sorted(study.best_overlap_assignment(cosines)), [0, 1])

    def test_rank_tracks_report_switch_without_crossing_claim(self):
        tracks = study.rank_switch_report([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 5, 4, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]])
        self.assertTrue(tracks["rank_5_or_6_switch_detected"])
        self.assertNotIn("crossing", tracks)

    def test_d6_distance_result_has_bounds(self):
        result = study.d6_distance(np.ones((5, 5, 3)), np.full((5, 5, 3), 0.5))
        self.assertLessEqual(result["lower"], result["upper"])

    def test_report_schema_is_public_safe(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "bressloff-branch-crossing.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["format"], "bressloff-branch-crossing-v1")
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(len(report["states"]), 3)
        self.assertNotRegex(path.read_text(encoding="utf-8"), r"(?i)[a-z]:[\\/](?:Users|Work)[\\/]")


if __name__ == "__main__":
    unittest.main()
