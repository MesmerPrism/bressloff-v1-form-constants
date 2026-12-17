import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("bridge", Path(__file__).with_name("bressloff_positive_even_bridge.py"))
subject = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)


class BridgeTests(unittest.TestCase):
    def test_portable_report_anchor_and_corrected_field_guard(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "reports").mkdir()
            anchor = root / "reports/bressloff-positive-odd-extension.json"
            row = {"input": {"path": "Figure38-123/positive_odd_extension/positive-odd-n45-gain-0.017199.npy",
                             "sha256": subject.HASHES["n45/0.017199"]},
                   "target_excess_gain": subject.EXACT_N45_ANCHOR_GAIN}
            anchor.write_text(json.dumps({"states": [row]}), encoding="utf-8")
            self.assertEqual(subject.validate_exact_anchor(root)["gain"], row["target_excess_gain"])
            row["target_excess_gain"] = 0.017199
            anchor.write_text(json.dumps({"states": [row]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                subject.validate_exact_anchor(root)
            path = root / subject.INSTALLED_N63_9_REFERENCE["path"]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                subject.corrected_field(root)

    def test_hash_guard_and_pause(self):
        self.assertTrue(subject.accepted_hash("x", "x"))
        with self.assertRaises(ValueError):
            subject.accepted_hash("x", "y")
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "PAUSE"
            self.assertFalse(subject.pause_present([marker]))
            marker.touch()
            self.assertTrue(subject.pause_present([marker]))

    def test_fourier_transfer_preserves_shape_and_is_explicit(self):
        import numpy as np
        field = np.zeros((3, 3, 2)); field[1, 1, 0] = 1.
        transferred = subject.centered_fourier_pad(field, 5)
        self.assertEqual(transferred.shape, (5, 5, 2))
        self.assertTrue(np.isfinite(transferred).all())

    def test_failed_brackets_are_retained(self):
        result = subject.bracket_record([(0.1, 0.2, 0.95), (0.2, -0.1, 0.8)])
        self.assertEqual(result[0]["classification"], "no_sign_change")
        self.assertEqual(result[1]["classification"], "failed_overlap")

    def test_report_flags_and_no_branch_proof(self):
        report = subject.make_report([], [], [], "cli", {})
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertFalse(report["stability_claim_allowed"])
        self.assertFalse(report["branch_claim_allowed"])
        self.assertIn("no branch proof", report["conclusion"].lower())

    def test_overlap_assignment_has_matrix_and_margins(self):
        import numpy as np
        left = [np.array([1., 0.]), np.array([0., 1.])]
        right = [np.array([0., -1.]), np.array([1., 0.])]
        result = subject.overlap_assignment(left, right)
        self.assertEqual(result["permutation"], [1, 0])
        self.assertEqual(len(result["overlap_matrix"]), 2)
        self.assertTrue(all(value > .99 for value in result["overlaps"]))
        self.assertTrue(all(value > .99 for value in result["assignment_margins"]))

    def test_overlap_controls_fail_clearly(self):
        with self.assertRaises(ValueError):
            subject.assert_overlap_controls([{"gain": 0.1, "accepted_controls": False}], [], {}, {}, 0.9, 0.9)


if __name__ == "__main__":
    unittest.main()
