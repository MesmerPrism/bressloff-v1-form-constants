import json
import unittest
from pathlib import Path

import numpy as np

import bressloff_gap_scan as scan


class GapScanTests(unittest.TestCase):
    def test_constants_and_zero_shift_are_locked(self):
        self.assertEqual(scan.M, 96)
        self.assertEqual(scan.SEED, 380121)
        report = Path(__file__).parents[1] / "reports" / "bressloff-gap-scan.json"
        self.assertEqual(json.loads(report.read_bytes())["shift"], [0., 0.])

    def test_canonical_source_guard(self):
        with self.assertRaises(FileNotFoundError):
            scan.make_field(Path("missing.npy"), 21, Path("."), Path("PAUSE"))

    def test_translation_vectors_have_two_components(self):
        field = np.zeros((3, 3, 96), dtype=float)
        field[0, 0, 0] = 1.0
        vectors = scan.translation_vectors(field)
        self.assertEqual(len(vectors), 2)
        self.assertEqual(vectors[0].shape, (3 * 3 * 96,))

    def test_report_contract_flags_are_false(self):
        # This checks the contract encoded by run without launching a solve.
        report = Path(__file__).parents[1] / "reports" / "bressloff-gap-scan.json"
        data = json.loads(report.read_bytes())
        self.assertIs(data["calibration_claim_allowed"], False)
        self.assertIs(data["stability_claim_allowed"], False)
        self.assertIn("2I+J", Path(__file__).with_name("bressloff_gap_scan.py").read_text())
        self.assertIn("which=LR", Path(__file__).with_name("bressloff_gap_scan.py").read_text())

    def test_metric_plane_is_phase_invariant_for_mixed_complex_vectors(self):
        rng = np.random.default_rng(7)
        base = rng.normal(size=(8, 2)) + 1j * rng.normal(size=(8, 2))
        left, _, _ = scan.metric_orthonormalize(base, lambda value: value)
        phases = np.exp(1j * np.array([0.3, -1.1]))
        right, _, _ = scan.metric_orthonormalize(base * phases, lambda value: value)
        cosines = scan.principal_cosines(left, right, lambda value: value)
        np.testing.assert_allclose(cosines, [1.0, 1.0], atol=1e-12)

    def test_metric_plane_rejects_numeric_rank_failure(self):
        singular = np.zeros((8, 2), dtype=complex)
        with self.assertRaises(ArithmeticError):
            scan.metric_orthonormalize(singular, lambda value: value)

    def test_no_dead_or_integration_path_language_in_owned_implementation(self):
        source = Path(__file__).with_name("bressloff_gap_scan.py").read_text()
        docs = Path(__file__).parents[1].joinpath("docs", "BRESSLOFF_GAP_SCAN.md").read_text()
        self.assertNotIn("if " + "False", source)
        self.assertNotIn("stag" + "ing/", source + docs)
        self.assertNotIn("work" + "er", source.lower() + docs.lower())


if __name__ == "__main__":
    unittest.main()
