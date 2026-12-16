import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_spatial_423 as field


class Spatial423Tests(unittest.TestCase):
    def test_inversion_projection_and_validation(self):
        x = np.arange(5 * 5 * 2, dtype=np.float64).reshape(5, 5, 2)
        y = field.inversion_even(x)
        self.assertLessEqual(field.inversion_metrics(y)["max"], 1e-15)
        self.assertTrue(np.isfinite(y).all())

    def test_periodic_inversion_fixes_origin(self):
        phase = np.arange(7) * (2 * np.pi / 7)
        z = (phase[:, None] + 2 * phase[None, :])[..., None]
        np.testing.assert_allclose(field.inversion_even(np.cos(z)), np.cos(z), atol=1e-14)
        np.testing.assert_allclose(field.inversion_even(np.sin(z)), 0.0, atol=1e-14)

    def test_warm_shape_rejects_bad_data(self):
        with self.assertRaises(ValueError):
            field.warm_interpolate(np.zeros((387, 387, 48), dtype=np.float64))

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.npz"
            x = np.zeros((3, 3, 2), dtype=np.float64)
            field._checkpoint(path, x, x, 2, [{"iteration": 1}, {"iteration": 2}], "a"*64)
            with np.load(path, allow_pickle=False) as saved:
                field._check_origin(saved, "a"*64)
                with self.assertRaises(ValueError):
                    field._check_origin(saved, "b"*64)
                with self.assertRaises(ValueError):
                    field._check_origin({}, "a"*64)
                self.assertEqual(tuple(saved["field"].shape), (3, 3, 2))
                self.assertEqual(int(saved["iteration"]), 2)

    def test_pause_between_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "PAUSE"
            field._check_pause(None)
            field._check_pause(p)
            p.touch()
            with self.assertRaises(RuntimeError):
                field._check_pause(p)

    def test_save_rejects_nonfinite(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                field._save_field(np.full((2, 2, 2), np.nan), Path(directory) / "x.npy")


if __name__ == "__main__":
    unittest.main()
