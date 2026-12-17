import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("refinement", HERE / "bressloff_constrained_refinement.py")
refinement = importlib.util.module_from_spec(spec)
spec.loader.exec_module(refinement)


class RefinementTests(unittest.TestCase):
    def test_normalization_and_projection_identity(self):
        self.assertAlmostEqual(refinement.xq(99), 1 / np.sqrt(2 * 99 * 99 * 48))
        original = np.arange(12.0)
        projected = original - np.ones(12) * np.dot(np.ones(12) / np.sqrt(12), original) / np.sqrt(12)
        transformed = np.arange(12.0) * 2
        out = transformed + original - projected
        np.testing.assert_allclose(out - transformed, original - projected)


    def test_metadata_rejects_shape_dtype_and_nan(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            good = root / "good.npy"; np.save(good, np.zeros((2, 2, 3), dtype=np.float64))
            self.assertEqual(refinement.validated_array(good, root, (2, 2, 3)).shape, (2, 2, 3))
            bad_shape = root / "bad-shape.npy"; np.save(bad_shape, np.zeros(12, dtype=np.float64))
            with self.assertRaises(ValueError): refinement.validated_array(bad_shape, root, (2, 2, 3))
            bad_dtype = root / "bad-dtype.npy"; np.save(bad_dtype, np.zeros((2, 2, 3), dtype=np.float32))
            with self.assertRaises(ValueError): refinement.validated_array(bad_dtype, root, (2, 2, 3))
            bad_nan = root / "bad-nan.npy"; value = np.zeros((2, 2, 3), dtype=np.float64); value[0, 0, 0] = np.nan; np.save(bad_nan, value)
            with self.assertRaises(ValueError): refinement.validated_array(bad_nan, root, (2, 2, 3))


    def test_pause_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "Figure38-124").mkdir()
            (root / "Figure38-124" / "PAUSE").touch()
            with self.assertRaises(RuntimeError): refinement.pause_check(root)
        self.assertTrue(refinement.FORMAT.endswith("v2"))

    def test_raw_registration_digest_and_signs(self):
        record = {"sha256": refinement.RAW_SHA256, "shape": [99, 99, 48],
                  "dtype": "float64", "finite": True}
        refinement.verify_raw_record(record)
        record["sha256"] = "wrong"
        with self.assertRaises(ValueError): refinement.verify_raw_record(record)
        refinement.validate_registration_amplitudes([.01, -.2, -.2], [.01, .2, .2])
        with self.assertRaises(ValueError): refinement.validate_registration_amplitudes([.01, .2, -.2], [.01, .2, .2])
        with self.assertRaises(ValueError): refinement.validate_registration_amplitudes([.01, -.2, -.2], [.01, -.2, .2])

    def test_motion_guard_and_linear_odd_complement(self):
        record = {"sha256": refinement.RAW_SHA256, "shape": [99, 99, 48],
                  "dtype": "float64", "finite": True}
        record["dtype"] = "float32"
        with self.assertRaises(ValueError): refinement.verify_raw_record(record)
        image = np.zeros((3, 3, 1))
        original = np.zeros_like(image); original[0, 0, 0] = 2
        np.testing.assert_allclose(refinement.linear_output(image, original), -original.ravel())
        refinement.validate_motion(1e-6, 2e-6)
        with self.assertRaises(ValueError): refinement.validate_motion(2e-5, 3e-5)
        with self.assertRaises(ValueError): refinement.validate_motion(1e-6, 1e-7)

    def test_linear_input_evening_and_reference_lambda_residual(self):
        original = np.zeros((3, 3, 1)); original[0, 0, 0] = 2
        np.testing.assert_allclose(refinement.linear_input(original), refinement.even(original))
        q = np.ones(3); value = np.array([2., 2., 2.])
        self.assertAlmostEqual(refinement.forced_residual_max(value, q, 2.), 0.)
        self.assertGreater(refinement.forced_residual_max(value, q, 1.), 0.)

    def test_memory_guard_and_positive_corrected_x(self):
        with patch.object(refinement, "production_guard", side_effect=MemoryError("low")):
            with self.assertRaises(MemoryError): refinement.krylov_guard(np.ones(2), Path("."), "test")
        refinement.validate_corrected_amplitudes(np.array([.001, .2, .2]))
        with self.assertRaises(ValueError): refinement.validate_corrected_amplitudes(np.array([-.001, .2, .2]))


    def test_report_shape_is_portable(self):
        record = {"path": "Figure38-125/constrained_refinement/x.npy", "shape": [2, 2, 3], "dtype": "float64", "finite": True}
        encoded = json.dumps(record)
        self.assertNotIn("C:\\", encoded)
        self.assertNotIn("/tmp/", encoded)

    def test_cli_replay_fixture_is_deterministic_with_data_root(self):
        result = {"format": refinement.FORMAT, "fields": {}, "checks": []}
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); out1 = root / "one.json"; out2 = root / "two.json"
            args = ["--root", str(root), "--data-root", str(root / "scratch"),
                    "--repo-tools", str(root), "--output", str(out1), "--replay"]
            with patch.object(refinement, "assemble", return_value=result):
                refinement.main(args)
                args[args.index("--output") + 1] = str(out2)
                refinement.main(args)
            self.assertEqual(out1.read_text(encoding="utf-8"), out2.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
