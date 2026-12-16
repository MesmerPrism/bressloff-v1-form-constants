import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_spatial_459 as field


class Spatial459Tests(unittest.TestCase):
    def test_grid_and_schedule_guard(self):
        self.assertEqual((field.N, field.M), (459, 96))
        self.assertEqual(field.core.c.schedule(field.Q, field.N)["nodes"], 4349)

    def test_inversion_projection_and_origin(self):
        x = np.arange(5 * 5 * 2, dtype=np.float64).reshape(5, 5, 2)
        y = field.core.inversion_even(x)
        self.assertLessEqual(field.core.inversion_metrics(y)["max"], 1e-15)
        phase = np.arange(7) * (2 * np.pi / 7)
        z = (phase[:, None] + 2 * phase[None, :])[..., None]
        np.testing.assert_allclose(field.core.inversion_even(np.cos(z)), np.cos(z), atol=1e-14)
        np.testing.assert_allclose(field.core.inversion_even(np.sin(z)), 0.0, atol=1e-14)

    def test_warm_shape_rejects_wrong_grid(self):
        with self.assertRaises(ValueError):
            field.warm_interpolate(np.zeros((423, 423, 48), dtype=np.float64))

    def test_checkpoint_roundtrip_guards_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.npz"
            x = np.zeros((field.N, field.N, field.M), dtype=np.float64)
            field.core._checkpoint(path, x, x, 1, [{"iteration": 1}], "source")
            loaded = field._load_checkpoint(path, "source", 100)
            self.assertEqual(loaded[2], 1)
            with self.assertRaises(ValueError):
                field._load_checkpoint(path, "other", 100)

    def test_nonfinite_export_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                field.core._save_field(np.full((2, 2, 2), np.nan), Path(directory) / "x.npy")


if __name__ == "__main__":
    unittest.main()
