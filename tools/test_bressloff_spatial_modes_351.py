import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_spatial_modes_351 as modes


class SpatialModes351Tests(unittest.TestCase):
    def test_constants_and_schedule_are_n351(self):
        self.assertEqual(modes.N, 351)
        self.assertEqual(modes.M, 96)
        self.assertEqual(modes.P, 1053)
        self.assertEqual(modes.ORDER, modes.schedule_nodes())
        self.assertGreater(modes.ORDER, 0)
        self.assertEqual(modes.ORDER, 3308)

    def test_warm_hashes_come_from_verified_eigenpairs(self):
        report = json.loads((modes.REPO_ROOT / "reports/bressloff-spatial-pair.json").read_bytes())
        self.assertEqual(modes._warm_hash("first"), report["first"]["eigenpair"]["vector_sha256"])
        self.assertEqual(modes._warm_hash("neighbor"), report["neighbor"]["eigenpair"]["vector_sha256"])

    def test_field_result_must_be_complete_without_pending_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            field = root / "m96-351.npy"
            np.save(field, np.zeros((modes.N, modes.N, modes.M), dtype=np.float64))
            digest = modes.sha256(field)
            (root / "result.json").write_text(json.dumps({"state": "running", "output_sha256": digest}), encoding="utf-8")
            with self.assertRaises(ValueError):
                modes.validate_field(field)

    def test_centered_padding_requires_equal_parity_and_preserves_values(self):
        source = np.zeros((5, 5, 2), dtype=np.float64)
        source[2, 2, 0] = 3.0
        padded = modes.centered_fourier_pad(source, 7)
        self.assertEqual(padded[3, 3, 0], 3.0)
        with self.assertRaises(ValueError):
            modes.centered_fourier_pad(source, 6)

    def test_field_and_warm_validation_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            field, warm = root / "field.npy", root / "warm.npy"
            np.save(field, np.zeros((5, 5, 2), dtype=np.float64))
            np.save(warm, np.zeros((5, 5, 2), dtype=np.float64))
            with self.assertRaises(ValueError):
                modes.validate_field(field)
            with self.assertRaises(ValueError):
                modes.validate_warm(warm, "first")

    def test_assemble_rejects_missing_or_unverified_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "first-351.json").write_text(json.dumps({"status": "time_limit"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                modes.assemble(root)

    def test_report_has_no_machine_metadata(self):
        report = Path(__file__).resolve().parents[1] / "reports/bressloff-spatial-modes-351.json"
        if report.is_file():
            document = json.loads(report.read_bytes())
            encoded = json.dumps(document)
            self.assertNotIn("elapsed_seconds", encoded)
            self.assertNotIn("pid", encoded.lower())


if __name__ == "__main__":
    unittest.main()
