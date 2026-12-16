import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("subject", HERE / "bressloff_positive_odd_extension.py")
subject = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = subject
spec.loader.exec_module(subject)


class ExtensionTests(unittest.TestCase):
    def test_centered_padding_preserves_zero_phase_triads(self):
        field = np.zeros((3, 3, 1))
        field[0, 0, 0] = 1.0
        padded = subject.centered_fourier_pad(field, 5)
        self.assertEqual(padded.shape, (5, 5, 1))
        self.assertTrue(np.isfinite(padded).all())

    def test_bracket_requires_finite_tracked_overlap(self):
        self.assertTrue(subject.accepted_bracket(-1.0, 1.0, 0.95))
        self.assertFalse(subject.accepted_bracket(-1.0, 1.0, 0.89))
        self.assertFalse(subject.accepted_bracket(-1.0, 1.0, np.nan))

    def test_roll_capture_guard_rejects_non_even_field(self):
        field = np.zeros((5, 5, 1))
        field[1, 2, 0] = 1.0
        with self.assertRaises(ValueError):
            subject.guard_positive_even(field, np.array([1.0, 0.5, 0.5]), 0.0)

    def test_quotient_norm_fraction_is_scale_independent(self):
        basis = np.eye(4)[:, :2]
        for scale in (0.4, 45, 1e5):
            _, raw_norm, overlaps, vector, fraction = subject.quotient_vector(
                scale * np.array([3., 0., 0., 4.]), basis)
            self.assertAlmostEqual(raw_norm, 5 * scale)
            np.testing.assert_allclose(overlaps, [0.6, 0.])
            np.testing.assert_allclose(vector, [0., 0., 0., 1.])
            self.assertAlmostEqual(fraction, 0.8)
        for z in (np.zeros(4), np.array([1., 0., 0., 1.e-8])):
            with self.assertRaises(ArithmeticError):
                subject.quotient_vector(z, basis)

    def test_best_assignment_preserves_crossing_identities(self):
        previous = np.eye(2)
        current = np.array([[0.1, 0.99], [0.99, 0.1]])
        result = subject.best_assignment(previous, current)
        self.assertEqual(result["permutation"], [1, 0])
        self.assertGreater(min(result["overlaps"]), 0.9)

    def test_exchange_correlation_has_expected_sign(self):
        field = np.zeros((3, 3, 2))
        field[0, 1, 0] = 1.0
        exchanged = subject.exchange_physical(field)
        self.assertAlmostEqual(subject.exchange_correlation(field), 0.0)
        self.assertAlmostEqual(subject.exchange_correlation(field + exchanged), 1.0)
        self.assertAlmostEqual(subject.exchange_correlation(field - exchanged), -1.0)


if __name__ == "__main__":
    unittest.main()
