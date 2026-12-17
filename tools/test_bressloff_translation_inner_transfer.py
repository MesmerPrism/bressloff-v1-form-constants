import hashlib
import pathlib
import tempfile
import unittest

from bressloff_translation_inner_transfer import (
    D, E, SCALE, TRANSFER_PIN, finite_positive, graph_lift_h, full_lower_bound,
    normalized_sha256,
)


class InnerTransferTests(unittest.TestCase):
    def test_scalar_constants_and_positive_guard(self):
        self.assertEqual((D, E, SCALE), (1.0e-8, 1.0e-8, 0.71))
        self.assertEqual(finite_positive(1.0e-6, "x"), 1.0e-6)
        with self.assertRaises(ValueError):
            finite_positive(0.0, "x")

    def test_synthetic_transfer_bound_can_fail(self):
        self.assertLess(full_lower_bound(1.0, 0.01, 0.0, 1.0, 0.0, 0.0002), 0.0)

    def test_synthetic_graph_lift_rejects_bad_complement(self):
        with self.assertRaises(ValueError):
            graph_lift_h(0.002, 1.8, 0.01, 1.0, 0.001)

    def test_real_transfer_report_pin(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        path = root / "reports" / "bressloff-translation-transfer.json"
        self.assertEqual(normalized_sha256(path), TRANSFER_PIN)

    def test_normalization_is_line_ending_invariant(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "pin.json"
            path.write_bytes(b"{\r\n  \"x\": 1\r\n}\r\n")
            expected = hashlib.sha256(b"{\n  \"x\": 1\n}\n").hexdigest().upper()
            self.assertEqual(normalized_sha256(path), expected)


if __name__ == "__main__":
    unittest.main()
