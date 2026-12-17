import sys
import unittest
import copy
import hashlib
import json
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_translation_edge as edge


class TranslationEdgeTests(unittest.TestCase):
    def test_direction_contract(self):
        self.assertEqual(edge.EDGE_RADII, (0.0105, 0.015))
        self.assertAlmostEqual(edge.WEAK_SHIFT_ANGLE, 0.419707927114631)
        self.assertGreater(edge.WEAK_SHIFT_ANGLE, 0.15)
        self.assertEqual(edge.SOURCE[21]["shape"], (21, 21, 96))
        self.assertEqual(edge.SOURCE[33]["shape"], (33, 33, 96))

    def test_deterministic_v0(self):
        first = edge.deterministic_v0(10)
        self.assertEqual(first.tolist(), edge.deterministic_v0(10).tolist())
        self.assertAlmostEqual(float(first @ first), 1.0)

    def test_compact_measurement_schema(self):
        measurement = {
            "damping_eigenvalues": [1.0] * 4,
            "eigsh_residuals": [0.0] * 4,
            "max_eigsh_residual": 0.0,
            "orthogonality_max_abs_off_diagonal": 0.0,
            "eigenvector_norms": [1.0] * 4,
            "sign_multipliers": [1.0] * 4,
            "pivot_indices": [0] * 4,
            "signed_pivot_values": [0.5] * 4,
            "v0": "deterministic normalized linspace(1,2,size)",
            "quantity": "ordinary damping eigenvalue of H; no growth-rate conversion and no global-bound interpretation",
        }
        self.assertNotIn("eigenvectors", measurement)
        self.assertNotIn("corresponding_growth_rates", measurement)
        edge.validate_compact_measurement(measurement, size=10)

    def test_corrupted_resume_prefix_is_rejected(self):
        report_path = Path(__file__).parents[1] / "reports" / "bressloff-translation-edge.json"
        candidate = json.loads(report_path.read_text(encoding="utf-8"))
        candidate["status"] = "memory_bounded_partial"
        off_axis = {}
        for case in candidate["cases"]:
            if case["radius_kind"] == "prior_control" and case["direction_kind"] == "stored_off_axis":
                off_axis[case["n"]] = case["angle"]
        edge.validate_resume_candidate(candidate, off_axis)
        corrupted = copy.deepcopy(candidate)
        corrupted["cases"][0]["radius"] = 0.0105
        with self.assertRaises(edge.ValidationError):
            edge.validate_resume_candidate(corrupted, off_axis)

    def test_lf_report_hash_and_authorized_raw_migration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_bytes(b"{\"a\": 1}\r\n")
            raw = hashlib.sha256(path.read_bytes()).hexdigest()
            normalized = hashlib.sha256(b"{\"a\": 1}\n").hexdigest()
            self.assertEqual(edge.lf_sha256(path), normalized)
            self.assertTrue(edge.accept_report_hash(raw, raw, normalized, normalized, raw))
            self.assertFalse(edge.accept_report_hash("stale", raw, normalized, normalized, raw))


if __name__ == "__main__":
    unittest.main()
