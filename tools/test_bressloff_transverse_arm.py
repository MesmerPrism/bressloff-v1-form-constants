import unittest

import numpy as np

import bressloff_transverse_arm as subject


class TransverseArmTests(unittest.TestCase):
    def test_exact_exchange_uses_negative_modular_indices(self):
        field = np.arange(3 * 3 * 4.0).reshape(3, 3, 4)
        expected = np.empty_like(field)
        for i in range(3):
            for j in range(3):
                for k in range(4):
                    expected[i, j, k] = field[i, (-i - j) % 3, (-k) % 4]
        np.testing.assert_array_equal(subject.exchange_physical(field), expected)

    def test_exchange_parity_is_not_plain_angular_reversal(self):
        field = np.zeros((5, 5, 6))
        field[1, 2, 1] = 1.0
        exchanged = subject.exchange_physical(field)
        self.assertEqual(np.count_nonzero(exchanged), 1)
        self.assertEqual(np.argwhere(exchanged)[0].tolist(), [1, 2, 5])

    def test_centered_spectral_leakage_detects_outside_diagonal_band(self):
        spectrum = np.zeros((5, 5), complex)
        spectrum[0, 4] = 1.0
        self.assertEqual(subject.centered_diagonal_leakage(spectrum), 1.0)
        spectrum[2, 2] = 1.0
        self.assertLess(subject.centered_diagonal_leakage(spectrum), 1.0)

    def test_parity_and_commutator_are_finite(self):
        rng = np.random.default_rng(4)
        vector = rng.normal(size=(5, 5, 4))
        parity = subject.parity_metrics(vector)
        self.assertGreater(parity["exchange_even_residual"], 0.1)
        self.assertGreater(parity["exchange_odd_residual"], 0.1)
        self.assertGreaterEqual(parity["even_share"] + parity["odd_share"], 0.99)

    def test_amplitude_projections_are_normalized_and_retain_three_components(self):
        waves = np.eye(3, 6)
        delta = np.arange(6, dtype=float)
        result = subject.amplitude_projections(waves, delta)
        np.testing.assert_allclose(result, [0.0, 1.0 / np.sqrt(5), 2.0 / np.sqrt(5)])
        self.assertAlmostEqual(np.linalg.norm(result), 1.0)
        with self.assertRaises(ValueError):
            subject.amplitude_projections(waves, np.array([0., 0., 0., 0., 1., 1.]))
        self.assertEqual(len(result), 3)

    def test_action_commutator_is_normalized_by_original_vector(self):
        class Block:
            def action(self, value):
                return 2.0 * value
        vector = np.ones((3, 3, 2))
        self.assertAlmostEqual(subject.block_action_exchange_commutator(Block(), vector), 0.0)

    def test_report_contract_is_public_safe(self):
        report = subject.make_report([], [], "python tools/bressloff_transverse_arm.py --input-base . --project-tools tools --work-dir Figure38-123/transverse_arm")
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertFalse(report["stability_claim_allowed"])
        self.assertNotIn("C:/", str(report))
        self.assertNotIn("\\", str(report))
        self.assertIn("--input-base .", report["reproducible_cli"])
        self.assertIn("--work-dir Figure38-123/transverse_arm", report["reproducible_cli"])


if __name__ == "__main__":
    unittest.main()
