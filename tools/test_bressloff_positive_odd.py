import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_positive_odd as subject


class PositiveOddTests(unittest.TestCase):
    def test_periodic_inversion_even_and_odd_sign(self):
        x = np.arange(25 * 25 * 2, dtype=float).reshape(25, 25, 2)
        even = subject.periodic_even(x)
        self.assertTrue(np.allclose(even, subject.periodic_even(even)))
        self.assertTrue(subject.has_sign_change(-1., 1.))
        self.assertFalse(subject.has_sign_change(-1., -1.))

    def test_overlap_gate_controls_brackets(self):
        self.assertTrue(subject.accepted_bracket(-1., 1., .9))
        self.assertFalse(subject.accepted_bracket(-1., 1., .899))
        self.assertFalse(subject.accepted_bracket(-1., -2., 1.))

    def test_hash_match_and_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "field.npy"
            path.write_bytes(b"positive-field")
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(subject.validate_hash(path, expected), expected)
            with self.assertRaises(ValueError):
                subject.validate_hash(path, "0" * 64)

    def test_translation_rank_failure_is_rejected(self):
        with self.assertRaises(ValueError):
            subject.translations(np.ones((5, 5, 2)))


if __name__ == "__main__":
    unittest.main()
