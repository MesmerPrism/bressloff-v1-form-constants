import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_spatial_field as field


class SpatialFieldTests(unittest.TestCase):
    def test_seed_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            seed = Path(directory) / "wrong.npy"
            np.save(seed, np.ones((3,3)))
            with self.assertRaisesRegex(ValueError, "N279 seed hash"):
                field.solve(seed, Path(directory))

    def test_history_window(self):
        rng = np.random.default_rng(42)
        xs, ds = [], []
        for i in range(12):
            x,d = rng.standard_normal((2,4,4,2))
            expected = field.ac.scaled_type2_candidate(x,d,xs+[x],ds+[d],memory=6)
            field.append_history(xs,ds,x,d)
            self.assertLessEqual(len(xs),7)
            got = field.ac.scaled_type2_candidate(x,d,xs,ds,memory=6)
            np.testing.assert_array_equal(expected[0],got[0])
            self.assertEqual(expected[1:],got[1:])

    def test_schedule_and_warm_shape(self):
        plan = field.c.schedule(field.Q, field.N)
        self.assertEqual(plan["n"], 315)
        self.assertGreater(plan["nodes"], 0)
        source = np.zeros((279, 279, 96), dtype=np.float64)
        self.assertEqual(field.warm_interpolate(source).shape, (315, 315, 96))

    def test_warm_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            field.warm_interpolate(np.zeros((279, 279, 48)))

    def test_checkpoint_roundtrip_is_not_final_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.npz"
            x = np.zeros((2, 2, 2))
            field._checkpoint(path, x, x, 3, [{"iteration": 3}])
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(saved["field"].shape, (2, 2, 2))
                self.assertEqual(int(saved["iteration"]), 3)
            self.assertFalse((Path(directory) / "m96-315.npy").exists())


if __name__ == "__main__":
    unittest.main()
