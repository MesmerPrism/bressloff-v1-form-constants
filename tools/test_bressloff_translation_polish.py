from pathlib import Path

import tempfile
import unittest

import numpy as np

import bressloff_translation_polish as polish


class TranslationPolishTests(unittest.TestCase):
    def test_inversion_even_projection_is_idempotent_and_preserves_shape(self):
        value = np.arange(5 * 5 * 4, dtype=float).reshape(5, 5, 4)
        projected = polish.even(value)
        self.assertEqual(projected.shape, value.shape)
        self.assertTrue(np.array_equal(projected, polish.even(projected)))
        self.assertFalse(np.allclose(projected, value))

    def test_source_validation_rejects_wrong_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.npy"
            np.save(bad, np.zeros((3, 3, 2)))
            with self.assertRaisesRegex(ValueError, "source hash mismatch"):
                polish.validate_source(bad)

    def test_report_claim_flags_and_reproducibility_shape(self):
        report = polish.report_skeleton("hash", (3, 3, 2))
        self.assertIs(report["stability_claim_allowed"], False)
        self.assertIs(report["calibration_claim_allowed"], False)
        self.assertTrue({"model_family", "source_key", "implementation_status", "public_claim_level", "rights_status"} <= set(report))
        self.assertIs(report["reproducibility"]["deterministic"], True)

    def test_operator_action_accepts_the_flattened_n33_interface(self):
        field = np.ones((3, 3, 4), dtype=float)
        operator = polish.N33FourierOperator(field, allow_synthetic=True)
        value = np.zeros((9, 4), dtype=float)
        action = operator.H(value)
        self.assertEqual(action.shape, value.shape)

    def test_initial_gate_detects_misplaced_intercept(self):
        with self.assertRaises(ArithmeticError):
            polish.translation_gate([0., 0.], 0., 0., initial=True)
        self.assertTrue(polish.translation_gate([0., 0.], 0., 0.)["pass"])

    def test_residual_goal_includes_both_sampling_grids(self):
        rows = {"5": {"max": 1e-15}, "7": {"max": 2e-14}}
        self.assertFalse(polish.goal_met(rows, 5e-15))
        rows["7"]["max"] = 4e-15
        self.assertTrue(polish.goal_met(rows, 5e-15))

    def test_odd_translation_coordinate_uses_signed_fourier_modes(self):
        x, y = np.indices((polish.N, polish.N))
        f = (np.cos(2*np.pi*x/polish.N) + np.cos(2*np.pi*y/polish.N))[:, :, None]
        basis, _ = polish.fourier_translation_basis(f)
        np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-14)
        modes = basis.reshape(polish.N, polish.N, 2)
        np.testing.assert_allclose(modes[1, 0], -modes[-1, 0], atol=1e-14)
        np.testing.assert_allclose(modes[0, 1], -modes[0, -1], atol=1e-14)
