import json
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bressloff_positive_odd_bandwidth as study


class PositiveOddBandwidthTests(unittest.TestCase):
    def test_gain_schedule_is_sequential_and_fixed(self):
        self.assertEqual(study.TARGET_GAINS, (0.09, 0.095, 0.10))
        self.assertEqual(study.RETAINED_N, 81)
        self.assertEqual(study.ANGULAR_M, 48)
        self.assertEqual(study.RESPONSE_MULTIPLES, (3, 5, 7))

    def test_pause_check_stops_when_marker_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "PAUSE"
            marker.touch()
            with self.assertRaises(RuntimeError):
                study.check_pause((marker,))

    def test_public_report_has_bounded_false_claim_flags(self):
        report = study.report_skeleton()
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertFalse(report["stability_claim_allowed"])
        self.assertFalse(report["branch_claim_allowed"])
        self.assertTrue(report["finite_grid_only"])
        self.assertIn("changed_quadrature_only", report["false_claim_flags"])

    def test_relative_paths_reject_absolute_and_private_locations(self):
        self.assertEqual(study.public_relative_path(Path("Figure38-123/x.npy")), "Figure38-123/x.npy")
        with self.assertRaises(ValueError):
            study.public_relative_path(Path("private") / "sample.npy")

    def test_n81_anchor_requires_expected_permutation_and_matching_signs(self):
        anchor = study.verify_anchor(
            prior_rates=study.N81_ANCHOR_RATES,
            prior_exchange=[1.0, -1.0],
            rank_rates=[-0.004370446812658968, -0.006666572502193158],
            rank_exchange=[-1.0, 1.0],
            tolerance=study.N81_ANCHOR_TOL,
        )
        self.assertEqual(anchor["permutation"], [1, 0])
        self.assertLess(anchor["max_relative_rate_error"], 0.01)

    def test_anchor_rejects_small_absolute_error_when_relative_error_exceeds_one_percent(self):
        with self.assertRaises(ArithmeticError):
            study.verify_anchor(
                prior_rates=[-0.005, -0.004],
                prior_exchange=[1, -1],
                rank_rates=[-0.0047, -0.00398],
                rank_exchange=[1, -1],
                tolerance=0.01,
            )

    def test_anchor_accepts_perturbed_rates_within_one_percent_and_matching_signs(self):
        anchor = study.verify_anchor(
            prior_rates=[-0.005, -0.004],
            prior_exchange=[1, -1],
            rank_rates=[-0.00497, -0.00402],
            rank_exchange=[1, -1],
            tolerance=0.01,
        )
        self.assertEqual(anchor["permutation"], [0, 1])
        self.assertTrue(anchor["signs_match"])
        self.assertTrue(anchor["exchange_signs_match"])
        self.assertLess(anchor["max_relative_rate_error"], 0.01)

    def test_assignment_rows_are_permuted_and_recalculated(self):
        assignment = {
            "permutation": [0, 1],
            "overlaps": [0.99, 0.98],
            "overlap_matrix": [[0.99, 0.01], [0.02, 0.98]],
            "threshold": 0.9,
            "accepted": True,
        }
        remapped = study.remap_assignment(assignment, [1, 0])
        self.assertEqual(remapped["permutation"], [1, 0])
        self.assertEqual(remapped["overlap_matrix"], [[0.02, 0.98], [0.99, 0.01]])
        self.assertEqual(remapped["overlaps"], [0.98, 0.99])
        self.assertTrue(remapped["accepted"])

    def test_offline_assembly_reads_only_ordered_raw_checkpoints(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for i, gain in enumerate(study.TARGET_GAINS, 1):
                state = {"target_excess_gain": gain, "input": {
                    "path": f"Figure38-124/positive_odd_bandwidth/positive-odd-bandwidth-n81-gain-{gain:.6f}.npy"}}
                path = work / f"checkpoint-{i:02d}.json"
                path.write_text(json.dumps({"state": state, "checkpoint": i}), encoding="utf-8")
            self.assertEqual(len(study.raw_states(work)), 3)
            state["rates_by_identity"] = [-1., -2.]
            path.write_text(json.dumps({"state": state, "checkpoint": 3}), encoding="utf-8")
            with self.assertRaises(ValueError):
                study.raw_states(work)
            path.write_text(json.dumps({"state": {}, "checkpoint": 2}), encoding="utf-8")
            with self.assertRaises(ValueError):
                study.raw_states(work)

    def test_saved_modes_require_two_modes_and_finite_errors(self):
        with self.assertRaises(ArithmeticError):
            study._validate_saved_modes({"translation_basis_rank": 2, "modes": []})

    def test_sensitivity_pass_uses_n81_denominator(self):
        self.assertAlmostEqual(study.relative_rate_difference(2.0, 1.999), 0.0005)
        summary = study.sensitivity_summary([0.0005, 0.0009])
        self.assertEqual(summary["result"], "passed")
        self.assertTrue(summary["all_identity_matches_within_threshold"])
        self.assertEqual(summary["within_threshold_flags"], [True, True])

    def test_sensitivity_fail_uses_n81_denominator(self):
        self.assertAlmostEqual(study.relative_rate_difference(2.0, 1.0), 0.5)
        summary = study.sensitivity_summary([0.0011, 0.002])
        self.assertEqual(summary["result"], "failed")
        self.assertFalse(summary["all_identity_matches_within_threshold"])
        self.assertEqual(summary["within_threshold_flags"], [False, False])

    def test_exchange_mismatch_is_rejected(self):
        with self.assertRaises(ArithmeticError):
            study.require_matching_exchange_signs([1, -1], [1, 1])

    def test_missing_reference_reports_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                study.load_reference_reports(tmp)

    def test_reference_reports_guard_expected_generated_values(self):
        root = Path.cwd()
        if not (root / "reports" / "bressloff-positive-odd-quadrature.json").is_file():
            self.skipTest("run from the generated project repository root")
        references = study.load_reference_reports(root)
        self.assertEqual(references["n81_anchor_signs"], [1, -1])
        self.assertEqual(len(references["n63_evidence"]), 3)


if __name__ == "__main__":
    unittest.main()
