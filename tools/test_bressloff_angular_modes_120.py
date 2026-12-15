import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_angular_modes_120 as modes


class AngularModes120Tests(unittest.TestCase):
    def test_axial_seed_interpolation_preserves_real_shape_and_norm(self):
        rng = np.random.default_rng(4)
        source = rng.standard_normal((3, 3, 96))
        result = modes.interpolate_axial_seed(source, 120)
        self.assertEqual(result.shape, (3, 3, 120))
        self.assertEqual(result.dtype, np.float64)
        self.assertTrue(np.isfinite(result).all())
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0, places=14)

    def test_field_sidecar_requires_matching_output_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m120-243.npy"
            sidecar = Path(directory) / "result.json"
            np.save(path, np.zeros((2, 2, 2), dtype=np.float64), allow_pickle=False)
            sidecar.write_text(json.dumps({"output_sha256": "wrong"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "output_sha256"):
                modes.load_verified_field(path, sidecar)

    def test_hash_helper_matches_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x"
            path.write_bytes(b"angular-120")
            expected = hashlib.sha256(b"angular-120").hexdigest()
            self.assertEqual(modes.sha256(path), expected)

    def test_centered_vector_rejects_nonfinite_or_wrong_shape(self):
        field = np.zeros((3, 3, 120), dtype=np.float64)
        with self.assertRaises(ValueError):
            modes.validate_centered_vector(field, np.zeros((3, 3, 119)))
        bad = np.zeros_like(field)
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            modes.validate_centered_vector(field, bad)

    def test_d_metric_projection_removes_saved_mode(self):
        saved = np.array([1., 0., 0.])
        d_saved = np.array([2., 0., 0.])
        raw = np.array([3., 4., 0.])
        projected = modes.projected_apply(lambda value: value, saved, d_saved, 2., raw)
        self.assertAlmostEqual(float(d_saved @ projected), 0.)

    def test_sidecar_requires_eigenpair_hash_and_check(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "first-120.npy"
            np.save(path, np.ones((1, 1, 1)), allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "eigenpair"):
                modes.validate_sidecar({"status": "converged"}, path)


if __name__ == "__main__":
    unittest.main()
