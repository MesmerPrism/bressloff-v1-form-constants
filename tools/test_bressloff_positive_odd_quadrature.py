import json
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bressloff_positive_odd_quadrature as study


class PositiveOddQuadratureTests(unittest.TestCase):
    def test_gain_schedule_is_sequential_and_fixed(self):
        self.assertEqual(study.TARGET_GAINS, (0.09, 0.095, 0.10))
        self.assertEqual(study.RETAINED_N, 63)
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

    def test_refined_anchor_requires_expected_permutation_and_matching_signs(self):
        anchor = study.verify_anchor(
            prior_rates=[-0.006761007214567839, -0.004424402291998499],
            prior_exchange=[1.0, -1.0],
            rank_rates=[-0.004424402291148821, -0.006761007216644299],
            rank_exchange=[-1.0, 1.0],
        )
        self.assertEqual(anchor["permutation"], [1, 0])
        self.assertLess(anchor["max_rate_error"], 1e-8)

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
                    "path": f"Figure38-123/positive_odd_quadrature/positive-odd-n63-gain-{gain:.6f}.npy"}}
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


if __name__ == "__main__":
    unittest.main()
