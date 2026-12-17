import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import bressloff_schur_fft as target


class SchurFftTests(unittest.TestCase):
    def test_retained_negative_indices_wrap_on_two_n_grid(self):
        self.assertEqual(target.retained_indices(5).tolist(), [0, 1, 2, 8, 9])

    def test_fft_product_matches_direct_physical_product(self):
        rng = np.random.default_rng(124)
        slope = rng.random((10, 10)) + 0.5
        x = rng.normal(size=(5, 5))
        observed = target.fft_product(slope, x, 5)
        expected = target.direct_product(slope, x, 5)
        np.testing.assert_allclose(observed, expected, rtol=2e-13, atol=2e-13)

    def test_column_lift_uses_the_exceptional_basis_vector(self):
        basis = np.arange(192.0).reshape(96, 2)
        op = SimpleNamespace(size=4, m=96, basis=basis)
        lifted = target.lifted_column(op, 3)
        self.assertEqual(lifted.shape, (4, 96))
        self.assertEqual(float(lifted[1, 0]), basis[0, 1])
        self.assertEqual(float(lifted[1, 1]), basis[1, 1])
        self.assertEqual(float(lifted[1, 2]), basis[2, 1])
        self.assertEqual(float(lifted[0].sum()), 0.0)

    def test_operator_rejects_wrong_shape_dtype_and_nonfinite_fields(self):
        for field in (np.zeros((3, 4, 96)), np.zeros((3, 3, 96), dtype=np.complex128),
                      np.full((3, 3, 96), np.nan)):
            with self.assertRaises(ValueError):
                target.validate_field(field)

    def test_pilot_only_covers_four_columns(self):
        with self.assertRaisesRegex(ValueError, "four"):
            target.run(None, None, None, None, columns=5)

    def test_pause_check_reads_actual_figure_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / "Figure38-124" / "schur_fft"
            work.mkdir(parents=True)
            (root / "Figure38-124" / "PAUSE").write_text("stop\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Figure38-124"):
                target._pause(work)


if __name__ == "__main__":
    unittest.main()
