import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bressloff_translation_refinement import (
    N, M, ANNULI, validate_field, geometric_intervals,
    annulus_lower_coefficient, evidence_certificate,
    _h_derivative, merge_intervals,
)
from bressloff_angular_rate import MU


class TranslationRefinementTests(unittest.TestCase):
    def test_constants_and_field_guard_are_n21_m96(self):
        self.assertEqual((N, M), (21, 96))
        with self.assertRaises(ValueError):
            validate_field(np.zeros((15, 15, 96)))
        self.assertEqual(len(ANNULI), 4)

    def test_geometric_intervals_are_adjacent_and_cover_grid_span(self):
        intervals = geometric_intervals(1.0e-4, 5.0e-4, 4)
        self.assertEqual(len(intervals), 4)
        self.assertEqual(intervals[0][0], 1.0e-4)
        self.assertEqual(intervals[-1][1], 5.0e-4)
        for left, right in zip(intervals, intervals[1:]):
            self.assertEqual(left[1], right[0])
            self.assertLess(left[0], left[1])

    def test_annulus_bound_retains_margin_and_reports_sign(self):
        result = annulus_lower_coefficient(
            a=1.0e-4, b=5.0e-4, a0_min=-1.0e-13, linear_norm=2.0e-8,
            curvature_min=0.01, curvature_norm=0.2, e0=8.0e-16,
            e1=2.91e-12, l1=0.5, l2=0.2, l3=1.0, w=1.9,
            g=0.0025, tau=1.0e-8)
        self.assertEqual(result["floating_margin"], 5.0e-12)
        self.assertIn("positive", result)
        self.assertIn("normalized_lower_coefficient", result)

    def test_evidence_certificate_uses_true_zero_schur_and_weyl_order(self):
        spectrum = {"sectors": {"zero": {
            "eigenvalues": [-1e-12, 2e-12, 0.001, 0.002],
            "estimated_error": 1e-6,
            "shift": [0.0, 0.0]}}}
        gap = {"rows": [{"label": "N21", "n": 21, "m": 96,
                         "high_reconstruction": {"coupling_sigma_upper": 0.1},
                         "high_coercivity_bound": {"coercivity": 0.08}}]}
        window = {"n": 21, "m": 96, "control": {
            "certificate": {"weyl_ordering": True}}}
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name, value in (("spectrum", spectrum), ("gap", gap), ("window", window)):
                path = Path(folder) / (name + ".json")
                path.write_text(json.dumps(value), encoding="utf-8")
                paths.append(path)
            with self.assertRaises(ValueError):
                evidence_certificate(*paths)

    def test_interval_merge_reports_connected_components(self):
        self.assertEqual(merge_intervals([(0.0, 1.0), (1.0, 2.0), (3.0, 4.0)]), [[0.0, 2.0], [3.0, 4.0]])

    def test_derivative_matches_finite_difference_for_noncommuting_slope(self):
        class FakeOperator:
            size = 2
            m = 2

            def __init__(self):
                self.matrix = np.array([[1.1, 0.35], [-0.2, 0.8]])

            def S(self, value):
                return self.matrix @ value

            def H(self, value, diagonal):
                return self.S(value - MU * (self.S(value) * diagonal))

        op = FakeOperator()
        z = np.array([[0.7, -0.3], [0.2, 0.9]])
        diagonal = np.array([[0.4, -0.1], [0.6, 0.25]])
        exact = -MU * op.S(op.S(z) * diagonal)
        calculated = _h_derivative(op, diagonal, z.ravel()).reshape(2, 2)
        h = 1.0e-6
        finite = (op.H(z, diagonal * h) - op.H(z, -diagonal * h)) / (2.0 * h)
        self.assertLess(np.linalg.norm(calculated - finite) / np.linalg.norm(finite), 1.0e-9)
        self.assertLess(np.linalg.norm(exact - finite) / np.linalg.norm(finite), 1.0e-9)


if __name__ == "__main__":
    unittest.main()
