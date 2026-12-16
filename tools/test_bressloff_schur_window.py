import unittest

import numpy as np

from bressloff_schur_window import (two_by_two_margin, validate_window_inputs,
                                    validate_weyl_ordering, window_bound,
                                    _certificate)


class SchurWindowTests(unittest.TestCase):
    def test_two_by_two_margin_requires_positive_principal_minor(self):
        matrix = np.array([[2.0, 0.25], [0.25, 1.0]])
        self.assertGreater(two_by_two_margin(matrix, 0.1), 0.0)
        self.assertLessEqual(two_by_two_margin(matrix, 0.1), np.linalg.eigvalsh(matrix).min())
        self.assertLess(two_by_two_margin(np.array([[0.1, 0.2], [0.2, 0.1]]), 0.0), 0.0)

    def test_window_bound_rejects_bad_dimensions_and_nonfinite_radius(self):
        with self.assertRaises(ValueError):
            validate_window_inputs(np.zeros((3, 3, 48)), (0.0, 0.0))
        with self.assertRaises(ValueError):
            validate_window_inputs(np.zeros((15, 15, 96)), (np.nan, 0.0))
        with self.assertRaises(ValueError):
            window_bound(np.eye(3), np.ones((3, 2)), 1.0)

    def test_window_bound_decreases_with_explicit_residual_and_uses_slack(self):
        matrix = np.diag([2.0, 3.0])
        residual = np.ones((4, 2))
        self.assertGreater(window_bound(matrix, residual, 0.5), 0.0)
        self.assertLess(window_bound(matrix, residual, 0.5),
                        window_bound(matrix, residual, 0.0))

    def test_certificate_includes_nonzero_baseline_residual_in_cross_error(self):
        a0 = np.diag([2.0, 3.0])
        projected = [np.zeros((2, 2)), np.zeros((2, 2))]
        margin, data = _certificate(0.0, a0, projected, [0.0, 0.0], 10.0, 1.0, 0.25)
        self.assertGreater(margin, 0.0)
        self.assertAlmostEqual(data["cross_error"], 0.25)

    def test_weyl_ordering_guard_rejects_bad_complement_order(self):
        validate_weyl_ordering(np.diag([1.0, 2.0]), 3.0, 0.1)
        with self.assertRaises(ValueError):
            validate_weyl_ordering(np.diag([1.0, 2.0]), 2.0, 0.1)


if __name__ == "__main__":
    unittest.main()
