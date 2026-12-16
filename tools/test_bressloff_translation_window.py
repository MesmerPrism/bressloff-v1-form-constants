import unittest
import tempfile
from pathlib import Path

import numpy as np

from bressloff_translation_window import (
    N, M, full_translation_columns, validate_field, validate_shift,
    circle_matrix_enclosure, annulus_lower_coefficient,
    gaussian_third_scalar, sharp_gaussian_maximum, third_directional_diagonal_bound,
    wider_tail_tau, trial_w_summary,
    _prior_certificate,
)


class TranslationWindowTests(unittest.TestCase):
    def test_prior_guard_allows_line_endings_but_rejects_altered_evidence(self):
        root = Path(__file__).resolve().parents[1] / "reports"
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name in ("spectrum", "gap", "window"):
                target = Path(folder) / (name + ".json")
                source = root / f"bressloff-schur-{name}.json"
                target.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
                paths.append(target)
            self.assertGreater(_prior_certificate(*paths)["full_complement_lower"], 0.)
            for path in paths:
                data = path.read_bytes()
                path.write_bytes(data + b" ")
                with self.assertRaisesRegex(ValueError, "digest"):
                    _prior_certificate(*paths)
                path.write_bytes(data.replace(b"\n", b"\r\n"))
            self.assertGreater(_prior_certificate(*paths)["full_complement_lower"], 0.)

    def test_guards_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            validate_field(np.zeros((N, N, M - 1)))
        with self.assertRaises(ValueError):
            validate_shift((0.0, np.inf))

    def test_full_translation_columns_use_signed_fft_without_orientation_projection(self):
        field = np.zeros((N, N, M), dtype=float)
        field[1, 2, 7] = 1.0
        columns = full_translation_columns(field)
        self.assertEqual(columns.shape, (N * N * M, 2))
        self.assertGreater(np.linalg.norm(columns[:, 0]), 0.0)
        self.assertGreater(np.linalg.norm(columns[:, 1]), 0.0)

    def test_sharp_gaussian_maximum_matches_dense_independent_grid(self):
        grid = np.linspace(-6.0, 6.0, 400001)
        dense = np.max(np.abs(gaussian_third_scalar(grid)))
        exact = sharp_gaussian_maximum()
        self.assertAlmostEqual(exact, 1.38011904616, places=10)
        self.assertLessEqual(dense, exact + 2.0e-5)
        self.assertGreaterEqual(third_directional_diagonal_bound(), 0.2 * 28.0 * exact * (1.003 ** 3) * 1.8)

    def test_angle_enclosure_covers_full_matrix_circle(self):
        a = np.diag([2.0, 1.0])
        b = np.array([[0.2, 0.0], [0.0, -0.1]])
        c = np.array([[0.0, 0.3], [0.3, 0.0]])
        result = circle_matrix_enclosure(a, b, c, grid_count=128)
        self.assertEqual(result["grid_count"], 128)
        self.assertLessEqual(result["enclosed_lower"], result["sampled_min"])
        self.assertGreater(result["curvature_min"], 0.0)

    def test_annulus_coefficient_includes_wider_tail(self):
        result = annulus_lower_coefficient(
            a=1.0e-4, b=5.0e-4, a0_min=-1.0e-13, linear_norm=2.0e-8,
            curvature_min=0.01, curvature_norm=0.2, e0=8.0e-16,
            e1=2.91e-12, l1=0.5, l2=0.2, l3=1.0, w=1.9,
            g=0.0025, tau=1.0e-8)
        self.assertIn("normalized_lower_coefficient", result)
        self.assertAlmostEqual(result["tail_tau"], 1.0e-8)
        self.assertGreater(result["complement_lower"], 0.0)
        self.assertGreater(result["implied_minimum"], -1.0)

    def test_trial_summary_is_compact(self):
        w = np.arange(24.0).reshape(2, 3, 4)
        result = trial_w_summary(w, np.zeros((12, 2)), np.zeros((12, 2)))
        self.assertNotIn("values", result)
        self.assertEqual(len(result["direction_norms"]), 2)


if __name__ == "__main__":
    unittest.main()
