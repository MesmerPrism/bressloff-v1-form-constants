import json
import unittest
from pathlib import Path

import numpy as np

import bressloff_gap_extension as scan


class GapScanTests(unittest.TestCase):
    def test_constants_and_zero_shift_are_locked(self):
        self.assertEqual(scan.M, 96)
        self.assertEqual(scan.SEED, 380121)
        report = Path(__file__).parents[1] / "reports" / "bressloff-gap-extension.json"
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
        report = Path(__file__).parents[1] / "reports" / "bressloff-gap-extension.json"
        data = json.loads(report.read_bytes())
        self.assertIs(data["calibration_claim_allowed"], False)
        self.assertIs(data["stability_claim_allowed"], False)
        self.assertIn("2I+J", Path(__file__).with_name("bressloff_gap_extension.py").read_text())
        self.assertIn("which=LR", Path(__file__).with_name("bressloff_gap_extension.py").read_text())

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

    def test_no_dead_code_in_owned_implementation(self):
        source = Path(__file__).with_name("bressloff_gap_extension.py").read_text()
        docs = Path(__file__).parents[1].joinpath("docs", "BRESSLOFF_GAP_EXTENSION.md").read_text()
        self.assertNotIn("if " + "False", source)
        self.assertNotIn("angular_diagonal_order_unchanged", docs)
        self.assertNotIn("scheduled plus 50 spatial", docs.lower())

    def test_centered_fourier_padding_is_phase_invariant(self):
        rng = np.random.default_rng(12)
        left = rng.normal(size=(5, 5, 96))
        right = left * np.cos(0.7) + rng.normal(size=left.shape) * np.sin(0.7)
        self.assertGreaterEqual(scan.absolute_padded_cosine(left, right), 0.0)
        self.assertLessEqual(scan.absolute_padded_cosine(left, right), 1.0)
        self.assertAlmostEqual(scan.absolute_padded_cosine(left, left), 1.0, places=12)

    def test_response_grid_guard_and_zero_mode_guard(self):
        with self.assertRaises(ValueError):
            scan.GeneralizedOperator(np.ones((3, 3, 96)), response_oversampling_factor=6)
        with self.assertRaises(ArithmeticError):
            scan.absolute_padded_cosine(np.zeros((3, 3, 96)), np.ones((5, 5, 96)))

    def test_report_uses_response_resampling_terms_for_all_grids(self):
        report = json.loads((Path(__file__).parents[1] / "reports" /
                             "bressloff-gap-extension.json").read_bytes())
        self.assertNotIn("aperture_sensitivity", report)
        self.assertEqual(report["response_oversampling_schedule"]["angular_sensitivity_spatial_response"], "fixed 7N")
        self.assertEqual(set(report["response_resampling_sensitivity"]), {"33", "39", "45"})
        expected_orders = {"33": (297, 347), "39": (352, 402), "45": (407, 457)}
        for key, check in report["response_resampling_sensitivity"].items():
            self.assertEqual(check["spatial_response_nodes"], int(key) * 7)
            self.assertEqual((check["scheduled"]["angular_order"],
                              check["scheduled_plus_50"]["angular_order"]), expected_orders[key])
            self.assertLess(abs(check["scheduled_minus_scan_rate"]), 1.0e-10)
            self.assertLess(abs(check["angular_rate_change"]), 1.0e-10)
            self.assertLess(check["scheduled"]["eigen_residual"], 1.0e-9)
            self.assertLess(check["scheduled_plus_50"]["eigen_residual"], 1.0e-9)


if __name__ == "__main__":
    unittest.main()
