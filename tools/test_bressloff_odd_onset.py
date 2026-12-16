import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_odd_onset as subject


class OddOnsetTests(unittest.TestCase):
    def test_periodic_inversion_is_involution_and_odd_projection(self):
        x = np.arange(25 * 25 * 2, dtype=float).reshape(25, 25, 2)
        self.assertTrue(np.allclose(subject.periodic_inversion(subject.periodic_inversion(x, x.shape), x.shape), x))
        y = subject.periodic_inversion_odd(x, x.shape)
        self.assertTrue(np.allclose(y, -subject.periodic_inversion(y, y.shape)))

    def test_targets_include_three_junction_points(self):
        self.assertEqual(subject.X_TARGETS[:3], (0.013, 0.014, 0.016))
        self.assertTrue(all(x > 0.01272895 for x in subject.X_TARGETS))

    def test_alpha4_seed_hash_and_shape(self):
        with tempfile.TemporaryDirectory() as name:
            control = Path(name) / "control.npy"
            report = Path(name) / "match.json"
            np.save(control, np.zeros((25, 25, 48)), allow_pickle=False)
            report.write_text(json.dumps({"rows": [{"alpha": 4, "field": {"sha256": subject.sha256(control)}}]}))
            self.assertEqual(subject.control_hash_guard(control, report), subject.sha256(control))
            self.assertEqual(np.load(control, allow_pickle=False).shape, (25, 25, 48))

    def test_track_pair_including_first_step(self):
        a = dict(rates=[-1.],mode_overlap_previous=None)
        b = dict(rates=[1.],mode_overlap_previous=.99)
        self.assertTrue(subject.tracked_crossing(a,b))
        self.assertFalse(subject.tracked_crossing(a,dict(b,rates=[-.5])))
        self.assertFalse(subject.tracked_crossing(a,dict(b,mode_overlap_previous=.01)))

    def test_generated_report_guards_residuals_parity_and_overlap(self):
        path = Path("reports/bressloff-odd-onset.json")
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["format"],"bressloff-odd-onset-v2")
        self.assertEqual(len(report["rows"]), 9)
        for row in report["rows"]:
            self.assertEqual(row["field_shape"], [25, 25, 48])
            self.assertEqual(len(row["field_hash"]), 64)
            self.assertTrue(row["unequal_x_gt_y"])
            self.assertGreater(row["product_magnitude"], 0.0)
            self.assertEqual(row["translation_rank"], 2)
            self.assertLess(max(row["full_unprojected_unshifted_residuals"]), 1e-9)
            self.assertLess(row["residuals"]["5"]["independent"], 1e-9)
            self.assertLess(row["periodic_inversion_parity_residual"], 1e-10)
        self.assertTrue(all(row["mode_overlap_previous_checked"] for row in report["rows"][1:]))


if __name__ == "__main__":
    unittest.main()
