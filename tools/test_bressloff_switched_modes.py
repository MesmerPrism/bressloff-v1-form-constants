import unittest
import json
from pathlib import Path

import numpy as np

import bressloff_switched_modes as study


class SwitchedModesTests(unittest.TestCase):
    def test_metric_normalization(self):
        metric = lambda x: x
        out = study.normalized_metric(np.array([3.0, 4.0]), metric)
        self.assertAlmostEqual(float(np.linalg.norm(out)), 1.0)

    def test_cross_metric_normalization(self):
        metric = lambda x: x*np.array([4., .25])
        v = np.array([.5, 0.])
        self.assertAlmostEqual(study.cross_overlap([2*v], [v], metric)[0][0], 1.)

    def test_factors_are_bounded(self):
        self.assertEqual(study.N25_FACTORS, (3, 5, 7))
        self.assertEqual(study.N45_FACTORS, (3, 5))

    def test_generated_report_schema_and_no_absolute_paths(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "bressloff-switched-modes.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["format"], "bressloff-switched-modes-v1")
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(len(report["states"]), 24)
        self.assertEqual({row["status"] for row in report["states"]}, {"resolved"})
        self.assertNotIn(":/" + "Users/", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
