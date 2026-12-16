import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_angular_modes_279 as modes


class AngularModes279Tests(unittest.TestCase):
    def test_constants_pin_the_119_calculation(self):
        self.assertEqual((modes.N, modes.M, modes.P), (279, 120, 837))
        self.assertEqual(modes.ORDER, 2617)
        self.assertEqual(modes.SOLVE_TIMEOUT_SECONDS, 3900.0)

    def test_axial_seed_interpolation_preserves_real_shape_and_norm(self):
        rng = np.random.default_rng(19)
        source = rng.standard_normal((3, 3, 96))
        result = modes.interpolate_axial_seed(source)
        self.assertEqual(result.shape, (3, 3, 120))
        self.assertEqual(result.dtype, np.float64)
        self.assertTrue(np.isfinite(result).all())
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0, places=14)

    def test_field_sidecar_requires_matching_hash_and_n279_m120_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m120-279.npy"
            sidecar = Path(directory) / "result.json"
            np.save(path, np.zeros((2, 2, 2), dtype=np.float64), allow_pickle=False)
            sidecar.write_text(json.dumps({"output_sha256": "wrong"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "output_sha256"):
                modes.load_verified_field(path, sidecar)

            sidecar.write_text(json.dumps({"output_sha256":modes.sha256(path), "aperture_nodes":2273}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mismatched parameters"):
                modes.load_verified_field(path, sidecar)

    def test_hash_helper_matches_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x"
            path.write_bytes(b"angular-279")
            expected = hashlib.sha256(b"angular-279").hexdigest()
            self.assertEqual(modes.sha256(path), expected)

    def test_d_metric_projection_removes_saved_mode(self):
        saved = np.array([1.0, 0.0, 0.0])
        d_saved = np.array([2.0, 0.0, 0.0])
        raw = np.array([3.0, 4.0, 0.0])
        projected = modes.projected_apply(lambda value: value, saved, d_saved, 2.0, raw)
        self.assertAlmostEqual(float(d_saved @ projected), 0.0)

    def test_sidecar_requires_eigenpair_hash_and_independent_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "first-279.npy"
            np.save(path, np.ones((1, 1, 1)), allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "eigenpair"):
                modes.validate_sidecar({"status": "converged"}, path)

    def test_aggregate_first_reference_checks_n279_vector_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vector = root / "tight-279.npy"
            np.save(vector, np.ones((modes.N, modes.N, 96)), allow_pickle=False)
            document = root / "polish.json"
            document.write_text(json.dumps({"runs": {"279": {
                "vector": vector.name,
                "vector_sha256": modes.sha256(vector),
                "rate": -1e-6,
                "metric_residual": 1e-12}}}), encoding="utf-8")
            pair = modes.load_verified_reference(document, vector, "first")
            self.assertEqual(pair["shifted_rate"], -1e-6)
            self.assertEqual(pair["independent_check"]["metric_residual"], 1e-12)


if __name__ == "__main__":
    unittest.main()
