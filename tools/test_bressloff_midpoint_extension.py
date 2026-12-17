"""Lightweight contract tests; no numerical imports or solver execution."""
import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
import bressloff_midpoint_extension as study


HERE = Path(__file__).parent
TOOL = HERE / "bressloff_midpoint_extension.py"


class MidpointExtensionContractTests(unittest.TestCase):
    def test_tool_is_syntax_valid(self):
        tree = ast.parse(TOOL.read_text(encoding="utf-8"))
        self.assertIsNotNone(tree)

    def test_report_metadata_and_actual_seed_contract(self):
        report = json.loads((HERE / ".." / "reports" / "bressloff-midpoint-extension.json").read_text())
        self.assertEqual(report["format"], "bressloff-midpoint-extension-v1")
        self.assertEqual(report["grid"], {"spatial": 45, "orientations": 72})
        for descriptor in report["input_seed_descriptors"].values():
            self.assertEqual(descriptor["shape"], [45, 45, 72])
            self.assertEqual(len(descriptor["sha256"]), 64)
        self.assertEqual(report["max_newton"], 24)

    def test_safe_relative_path_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                study.safe_relative_path(root, "../escape.npy", "seed")
            safe = study.safe_relative_path(root, "nested/field.npy", "seed")
            self.assertEqual(safe, (root / "nested" / "field.npy").resolve())

    def test_digest_descriptor_and_no_overwrite_basis(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "field.npy"
            path.write_bytes(b"generated-test-bytes")
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(study.field_descriptor(path), {"basename": "field.npy", "sha256": expected})

    def test_historical_terminal_requires_matching_grid_and_gain(self):
        valid = {"grid": {"spatial": 45, "orientations": 72}, "branch_switch": {
            "gain": .01032, "iterations": 12, "translation_gauge_residual": 2.,
            "checks": {name: value for name, value in {
                "residual_3n": 1., "residual_5n": 2., "residual_7n": 3.,
                "independent_residual_3n": 4., "independent_residual_5n": 5.,
                "independent_residual_7n": 6.}.items()}}}
        result = study.historical_terminal(valid, .01032, 45, 72)
        self.assertEqual(result["iterations"], 12)
        self.assertEqual(result["terminal_max"], 2.)
        self.assertEqual(result["all_checks_max"], 6.)
        with self.assertRaises(ValueError):
            study.historical_terminal(valid, .01033, 45, 72)

    def test_tight_acceptance_is_separate_from_native_status(self):
        result = {name: 0.5e-13 for name in (
            "residual_3n", "residual_5n", "residual_7n",
            "independent_residual_3n", "independent_residual_5n",
            "independent_residual_7n", "translation_gauge_residual")}
        self.assertTrue(study.tight_acceptance(result))
        result["residual_7n"] = 1.0e-13
        self.assertFalse(study.tight_acceptance(result))

    def test_historical_assertion_records_mismatch_without_suppressing_it(self):
        mismatch = study.historical_assertion(2.0, 1.0, 1.0e-12)
        self.assertTrue(mismatch["applicable"])
        self.assertFalse(mismatch["passed"])
        self.assertEqual(mismatch["mismatch"]["absolute_difference"], 1.0)
        self.assertFalse(study.historical_assertion(None, 1.0, 1.0e-12)["applicable"])


if __name__ == "__main__":
    unittest.main()
