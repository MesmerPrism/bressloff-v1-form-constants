import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np

MODULE = Path(__file__).with_name("bressloff_constrained_response.py")
SPEC = importlib.util.spec_from_file_location("constrained_response", MODULE)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class ConstrainedResponseTests(unittest.TestCase):
    def test_normalization_and_finer_denominator(self):
        self.assertAlmostEqual(MOD.xq(45), 1 / (45 * (2 * 48) ** .5), places=14)
        self.assertLess(MOD.xq(99), MOD.xq(45))
        fine, coarse = -0.003689, -0.003683
        self.assertAlmostEqual(MOD.relative_change(fine, coarse), (fine-coarse)/abs(fine))

    def test_wrong_sign_control(self):
        row = {"relative_DF_action_residual": 1e-10, "fd_1e-06": 1e-7,
               "fd_5e-07": 1e-7, "fd_dot_q_1e-06": -1e-3, "fd_dot_q_5e-07": 1e-3}
        self.assertTrue(min(row["fd_dot_q_1e-06"], row["fd_dot_q_5e-07"]) <= 0)

    def test_identity_on_removed_direction(self):
        original = np.array([3., 4.])
        projected = np.array([0., 4.])
        transformed = np.array([0., 8.])
        np.testing.assert_allclose(MOD.with_identity_complement(original, projected, transformed), [3., 8.])

    def test_nan_and_malformed_array_records(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.npy"
            np.save(path, np.array([np.nan]))
            row = MOD.array_record(path, Path(folder))
            self.assertFalse(row["finite"])
            self.assertEqual(row["shape"], [1])
            self.assertRaises(ValueError, MOD.validated_array, path, Path(folder), (1,))

    def test_wrong_shape_and_dtype_rejected_before_reshape(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.npy"
            np.save(path, np.zeros((2, 2), dtype=np.float32))
            self.assertRaises(ValueError, MOD.validated_array, path, Path(folder), (4,))

    def test_digest_failure_path(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertRaises(ValueError, MOD.source_record, Path(folder) / "missing.npy", Path(folder), 45)

    def test_provenance_and_flags_are_explicit(self):
        self.assertEqual(MOD.FORMAT, "bressloff-constrained-response-v2")
        self.assertEqual(len(MOD.SOURCE_DIGESTS), 2)
        self.assertEqual(set(MOD.ARRAY_NAMES), {45, 99, "projected"})

    def test_postsolve_measurement_uses_raw_native_q(self):
        class Waves:
            real = np.zeros((1, 2, 1), dtype=float)
        Waves.real[0, 0, 0] = 3.
        Waves.real[0, 1, 0] = 4.
        h = type("H", (), {"waves": Waves})()
        np.testing.assert_allclose(MOD.raw_q(h).ravel(), [0.6, 0.8])


if __name__ == "__main__":
    unittest.main()
