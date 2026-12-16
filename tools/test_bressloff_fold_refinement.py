import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_fold_refinement as subject


class FoldRefinementTests(unittest.TestCase):
    def test_ratio_targets_and_documented_fold(self):
        self.assertIn(0.679739, subject.RATIOS)
        self.assertLess(subject.JUNCTION_RATIO, 0.6805)

    def test_quadratic_gain_vertex(self):
        result = subject.quadratic_vertex([0.679, 0.6795, 0.680], [3.0, 2.0, 3.0])
        self.assertAlmostEqual(result["vertex_ratio"], 0.6795, places=8)

    def test_periodic_even_parity(self):
        x = np.arange(19 * 19 * 2, dtype=float).reshape(19, 19, 2)
        even = (x + np.roll(x[::-1, ::-1], (1, 1), (0, 1))) / 2
        self.assertLess(np.linalg.norm(even - np.roll(even[::-1, ::-1], (1, 1), (0, 1))), 1e-12)

    def test_generated_report_guards_when_present(self):
        path = Path("reports/bressloff-fold-refinement.json")
        if not path.exists():
            self.skipTest("report not generated")
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["resolutions"], {"n19": "N19 M48", "n25": "N25 M48"})
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertFalse(report["stability_claim_allowed"])
        self.assertEqual(report["odd_sign_check"]["status"], "checked_at_n25_root")
        self.assertLess(report["odd_sign_check"]["residuals"]["5"]["independent"], 5e-10)
        for resolution in ("n19_rows", "n25_rows"):
            for row in report[resolution]:
                self.assertTrue(row["positive_product"])
                self.assertTrue(row["unequal_from_hexagon"])
                self.assertTrue(row["x_less_than_y_fold_side"])
                self.assertLess(row["residuals"]["3"]["independent"], 5e-10)
                self.assertLess(row["residuals"]["5"]["independent"], 5e-10)
                self.assertLess(row["shape"]["eigen_residual"], 1e-9)
                self.assertEqual(row["field"]["shape"], [19 if resolution == "n19_rows" else 25, 19 if resolution == "n19_rows" else 25, 48])
                self.assertEqual(len(row["field"]["sha256"]), 64)
        self.assertLess(report["root_n19"]["bracket"]["width"], 2e-6)


if __name__ == "__main__":
    unittest.main()
