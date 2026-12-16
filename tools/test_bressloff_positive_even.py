import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_positive_even as subject


class PositiveEvenTests(unittest.TestCase):
    def test_periodic_inversion_even_projection_is_idempotent(self):
        x = np.arange(25 * 25 * 2, dtype=float).reshape(25, 25, 2)
        even = subject.periodic_even(x)
        self.assertTrue(np.allclose(even, subject.periodic_even(even)))
        self.assertLess(subject.periodic_even_residual(even), 1.e-14)

    def test_overlap_tracking_selects_mode_by_shape_not_rate_order(self):
        previous = np.array([1., 0.])
        candidates = [np.array([0., 1.]), np.array([.99, .1])]
        self.assertEqual(subject.match_mode(previous, candidates), 1)

    def test_four_mode_matching_handles_swapped_rank_and_phase(self):
        previous = [np.eye(4)[i] for i in range(4)]
        current = [-previous[1], previous[0], previous[3], -previous[2]]
        result = subject.match_modes(previous, current)
        self.assertEqual(result["permutation"], [1, 0, 3, 2])
        self.assertTrue(all(value > .99 for value in result["overlaps"]))
        self.assertFalse(any(result["ambiguous"]))

    def test_hash_match_and_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "field.npy"
            path.write_bytes(b"positive-even-field")
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(subject.validate_hash(path, expected), expected)
            with self.assertRaises(ValueError):
                subject.validate_hash(path, "0" * 64)

    def test_sign_bracket_requires_tracked_overlap(self):
        self.assertTrue(subject.accepted_bracket(-1., 1., .9))
        self.assertFalse(subject.accepted_bracket(-1., 1., .899))
        self.assertFalse(subject.accepted_bracket(-1., -2., 1.))

    def test_shape_difference_share_uses_all_four_physical_modes(self):
        h_waves = np.eye(3, 6)
        delta = np.arange(6, dtype=float)
        expected = 2 * np.sum((h_waves @ delta - np.mean(h_waves @ delta)) ** 2) / (
            delta.size * np.sum(delta ** 2))
        self.assertAlmostEqual(subject.shape_difference_share(h_waves, delta), expected)

    def test_shape_crosscheck_rejects_rate_mismatch(self):
        with self.assertRaises(ValueError):
            subject.validate_shape_crosscheck({"rate": 1.0, "eigen_residual": 0.0,
                                               "finite_difference_residual": 0.0}, 1.1)


if __name__ == "__main__":
    unittest.main()
