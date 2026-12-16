"""Tests for the angular fold report and archive."""
import hashlib
import json
import os
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
REPORT = HERE / "reports" / "bressloff-fold-angular.json"
WORK = Path(os.environ.get("FIGURE38_121_ANGULAR_WORK", "Figure38-121/fold_angular"))


class AngularFoldReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(REPORT.read_text(encoding="utf-8"))

    def test_metadata_and_dimensions(self):
        d = self.data
        self.assertEqual(d["format"], "bressloff-fold-angular-v1")
        self.assertFalse(d["calibration_claim_allowed"])
        self.assertFalse(d["stability_claim_allowed"])
        self.assertEqual((d["dimensions"]["m48"]["n"], d["dimensions"]["m48"]["m"]), (25, 48))
        self.assertEqual((d["dimensions"]["m72"]["n"], d["dimensions"]["m72"]["m"]), (25, 72))
        self.assertNotEqual(d["dimensions"]["m48"]["critical_q"], d["dimensions"]["m72"]["critical_q"])
        self.assertAlmostEqual(d["critical_q_confound"]["m72_minus_m48"], 5.72e-8, delta=2e-9)

    def test_input_hash_and_archive_shapes(self):
        locked = self.data["locked_input"]["root_field"]
        self.assertEqual(len(locked["shape"]), 3)
        self.assertEqual(tuple(locked["shape"]), (25, 25, 48))
        prior = json.loads((HERE / "reports" / "bressloff-fold-refinement.json").read_bytes())
        saved = next(x["field"] for x in prior["representatives"] if x["label"] == "root-n25")
        self.assertEqual(locked["sha256"], saved["sha256"])
        for item in (self.data["representative_fields"] +
                     [self.data["m72_root"]["field"]] +
                     [entry["field"] for entry in self.data["narrow_fields"]]):
            path = WORK / item["path"]
            self.assertEqual(path.name, item["path"])
            self.assertRegex(item["sha256"], r"^[a-f0-9]{64}$")
            if WORK.exists() or "FIGURE38_121_ANGULAR_WORK" in os.environ:
                self.assertTrue(path.is_file())
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), item["sha256"])
            self.assertEqual(item["shape"][:2], [25, 25])
            self.assertIn(item["shape"][2], (48, 72))

    def test_rates_residuals_and_tracking(self):
        for rows in (self.data["m48_rows"], self.data["m72_rows"]):
            self.assertEqual(len(rows), 5)
            self.assertLess(rows[0]["shape"]["rate"], 0)
            self.assertGreater(rows[-1]["shape"]["rate"], 0)
            for row in rows:
                self.assertTrue(row["positive_product"])
                self.assertTrue(row["x_less_than_y_fold_side"])
                self.assertLess(row["shape"]["unprojected_eigen_residual"], 2e-12)
                self.assertGreater(row["shape"]["difference_share"], .95)
                for defect in row["residuals"].values():
                    self.assertLess(defect["independent"], 1e-10)
        root = self.data["m72_root"]["metrics"]
        self.assertTrue(root["positive_product"] and root["x_less_than_y_fold_side"])
        self.assertLess(root["residuals"]["5"]["independent"], 1e-10)
        self.assertLessEqual(self.data["m72_root"]["bracket"]["width"], 1.47e-6)

    def test_narrow_bracket_and_fixed_q_control(self):
        d = self.data
        self.assertEqual(d["locked_input"]["narrow_bracket"], [0.6797382812500044, 0.6797397460937543])
        self.assertEqual(len(d["m48_narrow_rows"]), 2)
        self.assertEqual(len(d["m72_narrow_rows"]), 2)
        for rows in (d["m48_narrow_rows"], d["m72_narrow_rows"], d["m72_fixed_old_q_rows"]):
            self.assertLess(rows[0]["shape"]["rate"], 0)
            self.assertGreater(rows[1]["shape"]["rate"], 0)
            for row in rows:
                self.assertLess(row["shape"]["unprojected_eigen_residual"], abs(row["shape"]["rate"]))
                self.assertLess(row["residuals"]["3"]["independent"], 1e-10)

    def test_centered_fits_are_convex_and_consistent(self):
        a = self.data["m48_gain_fit"]
        b = self.data["m72_gain_fit"]
        self.assertGreater(a["coefficients_descending"][0], 0)
        self.assertGreater(b["coefficients_descending"][0], 0)
        self.assertLess(abs(a["vertex_ratio"] - b["vertex_ratio"]), 1e-6)


if __name__ == "__main__":
    unittest.main()
