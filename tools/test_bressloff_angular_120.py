import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_angular_120 as m


class Angular120Tests(unittest.TestCase):
    def test_invalid_input_hash_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.npy"
            np.save(path, np.zeros((243, 243, 96), dtype=np.float64))
            with self.assertRaises(ValueError):
                m.solve(path, Path(d) / "work", Path(d) / "out.npy", Path(d) / "result.json", max_iterations=1)

    def test_invalid_intermediate_state_rejected(self):
        with self.assertRaises(ValueError):
            m.rhs(np.zeros((243, 243, 119), dtype=np.float64), 243, .5, 1., .01, 2273)
        with self.assertRaises(ValueError):
            m.rhs(np.full((243, 243, 120), np.nan), 243, .5, 1., .01, 2273)

    def test_inversion_about_zero_and_real_nyquist(self):
        x = np.cos(2*np.pi*np.arange(5)/5)[:,None,None]*np.ones((1,5,1))*(-1.)**np.arange(96)
        y = m.axial_interpolate(x, 120)
        self.assertLess(m.inversion_error(y), 1e-14)
        self.assertGreater(m.inversion_error(np.roll(y,1,axis=0)), .1)
        checks = m.axial_checks(x,y)
        self.assertLess(checks["nyquist_half_max_error"], 1e-14)
        self.assertLess(checks["retained_fourier_coefficient_max"],1e-14)

    def test_nyquist_split_and_symmetry_checks_are_finite(self):
        x = np.zeros((2, 2, 96), dtype=np.float64)
        y = m.axial_interpolate(x, 120)
        checks = m.axial_checks(x, y)
        self.assertEqual(y.shape, (2, 2, 120))
        self.assertTrue(all(np.isfinite(v) for v in checks.values() if isinstance(v, float)))
        self.assertEqual(checks["retained_fourier_coefficient_max"], 0.0)


if __name__ == "__main__":
    unittest.main()
