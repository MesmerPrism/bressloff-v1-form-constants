import unittest

import numpy as np

import bressloff_phase_path as study


class PhasePathTests(unittest.TestCase):
    def test_product_phase_is_translation_invariant(self):
        amplitudes = np.array([0.02 * np.exp(0.3j), 0.01 * np.exp(-0.7j),
                               0.015 * np.exp(0.4j)])
        translated = amplitudes * np.exp(1j * np.array([0.8, -0.2, -0.6]))
        self.assertAlmostEqual(study.invariant_product_phase(amplitudes),
                               study.invariant_product_phase(translated))

    def test_secant_predictor_uses_two_distinct_states(self):
        old = {"u": np.zeros((1, 1, 1)), "gain_excess": 1.0}
        current = {"u": np.ones((1, 1, 1)), "gain_excess": 2.0}
        predicted = study.secant_predictor(old, 1.0, current, 1.5, 2.0)
        self.assertAlmostEqual(float(predicted[0][0, 0, 0]), 2.0)
        self.assertAlmostEqual(predicted[1], 3.0)

    def test_assemble_records_endpoint_and_rank_contract(self):
        row = {
            "target_phase": -0.1, "recovered_phase": -0.1,
            "gain_excess": 0.001, "residual_3n": 1e-15,
            "residual_5n": 1e-15, "independent_residual": 1e-15,
            "phase_error": 0.0, "all_amplitudes_nonzero": True,
            "rank_condition_estimate": 12.0, "amplitude_min": 0.01,
        }
        report = study.assemble({"rows": [{"status": "seed", "metrics": row}]})
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertIn("endpoint_verification", report)
        self.assertIn("rank_condition_estimate", report["endpoint_verification"]["endpoint"])

    def test_pause_marker_is_environment_configured(self):
        self.assertEqual(study.PAUSE_MARKER, "BRESSLOFF_PAUSE_MARKER")

    def test_phase_jacobian_matches_first_variation(self):
        waves = np.zeros((3, 4), dtype=complex)
        waves[0, 0] = 1.0
        waves[1, 1] = 1.0
        waves[2, 2] = 1.0
        h = type("H", (), {"waves": waves, "mode": type("M", (), {"size": 4, "shape": (4, 1, 1)})()})()
        u = np.array([[[0.8]], [[0.6]], [[0.4]], [[0.2]]])
        perturbation = np.array([[[0.1]], [[-0.2]], [[0.3]], [[0.4]]])
        error = study.phase_jacobian_error(h, u, 0.2, perturbation)
        self.assertLess(error, 1.e-7)

    def test_square_bordered_system_has_translation_gain_and_phases(self):
        self.assertEqual(study.border_dimension(11), 14)


if __name__ == "__main__":
    unittest.main()
