import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_orbit_tangent as study


class OrbitTangentTests(unittest.TestCase):
    def test_finite_field_rejects_bad_shape_and_nan(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.npy"
            np.save(path, np.zeros((3, 3, 2)))
            with self.assertRaises(ValueError):
                study.finite_field(path, (5, 5, 2))
            np.save(path, np.full((5, 5, 2), np.nan))
            with self.assertRaises(ValueError):
                study.finite_field(path, (5, 5, 2))

    def test_phase_delta_wraps(self):
        self.assertAlmostEqual(study.phase_delta(-np.pi + .01, np.pi - .01), .02)

    def test_action_preserves_finite_shape(self):
        field = np.zeros((5, 5, 6), dtype=float)
        field[1, 2, 0] = 1.0
        action = next(study.orbit.symmetries(6))
        action["axes"] = action["axes"].tolist()
        result = study.apply_action(field, action, [0.0, 0.0])
        self.assertEqual(result.shape, field.shape)
        self.assertTrue(np.isfinite(result).all())

if __name__ == "__main__":
    unittest.main()
