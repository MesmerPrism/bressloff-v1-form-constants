import json
import tempfile
import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_spatial_pair as pair


class SpatialPairTests(unittest.TestCase):
    def test_reject_mismatched_metadata_and_nonfinite_residual(self):
        prior = pair._read_json(pair.REPO_ROOT / "reports/bressloff-spatial-pair.json")
        a,b = prior["first"],prior["neighbor"]
        h = a["input"]["sha256"]
        pair.validate_mode(a,"first",h)
        pair.validate_mode(b,"neighbor",h,a["eigenpair"]["vector_sha256"])
        with self.assertRaises(ValueError):
            pair.validate_mode(b,"neighbor",h,"wrong")
        with self.assertRaises(ValueError):
            pair.validate_mode(a,"first","wrong")
        a["eigenpair"]["independent_check"]["metric_residual"] = float("nan")
        with self.assertRaises(ValueError):
            pair.validate_mode(a,"first",h)

    def test_centered_fourier_zero_padding_preserves_origin(self):
        source = np.zeros((5, 5, 2), dtype=np.float64)
        source[2, 2, 0] = 3.0
        source[1, 4, 1] = -2.0
        padded = pair.centered_fourier_pad(source, 7)
        self.assertEqual(padded.shape, (7, 7, 2))
        self.assertEqual(padded[3, 3, 0], 3.0)
        self.assertEqual(padded[2, 5, 1], -2.0)

    def test_invalid_field_and_warm_shapes_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            field = root / "field.npy"
            warm = root / "warm.npy"
            np.save(field, np.zeros((5, 5, 2), dtype=np.float64))
            np.save(warm, np.zeros((5, 5, 2), dtype=np.float64))
            with self.assertRaises(ValueError):
                pair.validate_inputs(field, warm, 315, 96)

    def test_assemble_rejects_unverified_intermediate(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "first-315.json"
            report.write_text(json.dumps({"status": "time_limit"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                pair.assemble(report.parent, report_path=report.parent / "assembled.json")

    def test_provenance_hash_guard_uses_report_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            field = root / "m96-315.npy"
            value = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
            np.save(field, value)
            digest = pair.sha256(field)
            (root / "result.json").write_text(json.dumps({"output_sha256": digest}), encoding="utf-8")
            self.assertEqual(pair.verify_field_provenance(field), digest)
            (root / "result.json").write_text(json.dumps({"output_sha256": "0" * 64}), encoding="utf-8")
            with self.assertRaises(ValueError):
                pair.verify_field_provenance(field)

    def test_validated_neighbor_report_exposes_real_warm_hash(self):
        report = json.loads((Path(__file__).resolve().parents[1] / "reports/bressloff-angular-neighbor-fine.json").read_bytes())
        self.assertEqual(pair.expected_warm_hash("neighbor"), report["eigenpair"]["vector_sha256"])
        self.assertEqual(len(pair.expected_warm_hash("first")), 64)

    def test_assembled_report_uses_n315_as_interval_denominator(self):
        report_path = Path(__file__).resolve().parents[1] / "reports/bressloff-spatial-pair.json"
        report = json.loads(report_path.read_bytes())
        first = report["first"]["eigenpair"]
        polish = json.loads((Path(__file__).resolve().parents[1] / "reports/bressloff-angular-polish.json").read_bytes())["runs"]["279"]
        expected = pair.differences(polish["rate"], first["shifted_rate"],
                                    polish["metric_residual"], first["independent_check"]["metric_residual"])
        self.assertEqual(report["relative_rate_differences"]["first_279_to_315"], expected)
        self.assertNotIn("elapsed_seconds", report["first"])
        self.assertNotIn("next_discriminating_step", report)


if __name__ == "__main__":
    unittest.main()
