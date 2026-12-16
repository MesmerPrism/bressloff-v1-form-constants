import unittest

import numpy as np

from bressloff_window_refinement import (validate_n21_field, validate_n21_spectrum,
                                         verify_orthonormal)


class WindowRefinementTests(unittest.TestCase):
    def test_n21_field_guard_is_dimension_and_finiteness_specific(self):
        with self.assertRaises(ValueError):
            validate_n21_field(np.zeros((15, 15, 96)), (0.0, 0.0))
        bad = np.zeros((21, 21, 96))
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_n21_field(bad, (0.0, 0.0))

    def test_spectrum_guard_requires_all_ordered_882_values(self):
        with self.assertRaises(ValueError):
            validate_n21_spectrum({"shift": [0.0, 0.0], "n": 21, "m": 96,
                                   "eigenvalues": [0.0] * 881})
        with self.assertRaises(ValueError):
            validate_n21_spectrum({"shift": [0.0, 0.0], "n": 21, "m": 96,
                                   "eigenvalues": list(range(882))[::-1]})

    def test_orthonormality_guard_rejects_nonorthogonal_basis(self):
        verify_orthonormal(np.eye(4, 2))
        with self.assertRaises(ValueError):
            verify_orthonormal(np.ones((4, 2)))


if __name__ == "__main__":
    unittest.main()
