"""Tests for the local fold normal-form report."""
import json
import unittest
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "reports" / "bressloff-fold-normal-form.json"


class FoldNormalFormTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(REPORT.read_text(encoding="utf-8"))
        cls.nf = cls.data["normal_form"]

    def test_metadata_and_locked_input(self):
        d = self.data
        self.assertEqual(d["format"], "bressloff-fold-normal-form-v1")
        self.assertFalse(d["calibration_claim_allowed"])
        self.assertFalse(d["stability_claim_allowed"])
        self.assertEqual(d["locked_input"]["field"]["shape"], [25, 25, 48])
        self.assertEqual(len(d["locked_input"]["field"]["sha256"]), 64)
        self.assertEqual((d["n"], d["m"], d["aperture_nodes"]), (25, 48, 96))

    def test_parity_transversality_and_quadratic_nondegeneracy(self):
        self.assertLess(self.nf["mode"]["parity_relative"], 1e-12)
        self.assertLess(self.nf["mode"]["full_residual"], 1e-9)
        self.assertLess(self.nf["right_jacobian_residual"], 1e-9)
        self.assertLess(self.nf["left_adjoint_residual"], 1e-9)
        self.assertLess(self.nf["adjoint_identity_error"], 1e-10)
        self.assertGreater(abs(self.nf["transversality_a"]), 1e-6)
        self.assertGreater(abs(self.nf["quadratic_b"]), 1e-8)

    def test_finite_difference_and_curvature_cross_check(self):
        rows = self.nf["quadratic_finite_differences"]
        self.assertEqual(len(rows), 4)
        values = [row["b"] for row in rows]
        self.assertLess(max(values) - min(values), 2e-8)
        comparison = self.data["curvature_comparison"]
        self.assertLess(abs(comparison["relative_difference"]), .01)

    def test_simple_even_sector(self):
        simple = self.data["simplicity"]
        self.assertLess(simple["imaginary_max"], 1e-11)
        self.assertLess(max(simple["residuals"]), 1e-9)
        self.assertGreater(simple["leading_to_next_gap"], 1e-7)


if __name__ == "__main__":
    unittest.main()
