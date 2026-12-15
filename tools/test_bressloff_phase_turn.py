import unittest
import json
from pathlib import Path

import bressloff_phase_turn as study


class PhaseTurnTests(unittest.TestCase):
    def test_targets_use_half_step_window(self):
        self.assertEqual(study.TARGETS[0], 16.0)
        self.assertEqual(study.TARGETS[-1], 22.0)
        self.assertTrue(all(b - a <= 0.5 for a, b in zip(study.TARGETS, study.TARGETS[1:])))

    def test_near_acceptance_keeps_tight_diagnostics(self):
        row = {"residual_p3n": 2e-14, "residual_p5n": 8e-11,
               "independent_residual_p3n": 3e-14, "gauge_residual_inf": 2e-14}
        result = study.classify(row)
        self.assertEqual(result, "converged_near")
        self.assertLess(row["residual_p5n"], 1e-10)

    def test_phase_turn_reports_direction_without_calling_it_a_fold(self):
        rows = [{"status": "converged", "normalized_alpha": 18.0, "invariant_product_phase_unwrapped": -1.5,
                 "gain": 1., "amplitude_magnitudes": [1.]},
                {"status": "converged", "normalized_alpha": 19.0, "invariant_product_phase_unwrapped": -1.4,
                 "gain": 2., "amplitude_magnitudes": [1.]},
                {"status": "converged", "normalized_alpha": 20.0, "invariant_product_phase_unwrapped": -1.45,
                 "gain": 3., "amplitude_magnitudes": [1.]}]
        result = study.turn_summary(rows)
        self.assertEqual(result["phase_max_alpha"], 19.0)
        self.assertFalse(result["solution_fold_claim"])

    def test_report_metadata_contract(self):
        report = study.assemble([], None)
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(report["source_key"], "bressloff-2001")
        self.assertIn("next_discriminating_step", report)

    def test_generated_report_has_independent_turn_grids(self):
        report = json.loads((Path(__file__).parents[1] / "reports/bressloff-phase-turn.json").read_bytes())
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(set(report["grids"]), {"25", "31"})
        self.assertEqual(report["grids"]["25"]["phase_max_alpha"], 19.0)
        self.assertEqual(report["grids"]["31"]["phase_max_alpha"], 19.0)
        self.assertFalse(report["grids"]["25"]["solution_fold_claim"])
        self.assertLess(report["n45_prolonged_check"]["residual_p5n"], 1.e-10)


if __name__ == "__main__":
    unittest.main()
