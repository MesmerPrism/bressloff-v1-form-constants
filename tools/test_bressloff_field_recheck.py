import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_field_recheck as check


class FieldRecheckTests(unittest.TestCase):
    def test_signed_restrict_preserves_native_modes(self):
        n, p = 6, 18
        x = np.zeros((p, p), dtype=complex)
        for i, j in ((0, 0), (1, 2), (-2, 1), (3, -2)):
            x[i % p, j % p] = i + 2j
        got = check.signed_restrict(x, n)
        signed = np.rint(np.fft.fftfreq(n) * n).astype(int)
        self.assertTrue(np.array_equal(got, x[np.ix_(signed % p, signed % p)]))

    def test_drift_uses_fine_denominator(self):
        coarse = np.ones((2, 2, 1))
        fine = np.full((2, 2, 1), 2.0)
        row = check.drift(coarse, fine)
        self.assertAlmostEqual(row["relative_rms"], 0.5)

    def test_invalid_field_and_grid_rejected(self):
        field = np.zeros((4, 4, 96), dtype=np.float64)
        with self.assertRaises(ValueError):
            check.check_one(field, 4, 4)
        field[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            check.check_one(field, 4, 12)


if __name__ == "__main__":
    unittest.main()
