import unittest
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
import bressloff_schur_modes as schur


class SchurModesTests(unittest.TestCase):
    def test_radius_majorant_is_frequency_dependent_and_positive(self):
        gamma, radius = schur.high_majorant(243, 1.0036017573926368, 1e-8)
        values = gamma[np.isfinite(gamma)]
        self.assertGreater(values.min(), 0.)
        self.assertGreater(values.max() - values.min(), 1e-8)
        self.assertTrue(np.all(np.diff(values[np.argsort(radius[np.isfinite(gamma)])]) >= 0))

    def test_mixed_complex_trials_bound_actual_schur_spectrum(self):
        rng = np.random.default_rng(116)
        def sample(n):
            return rng.normal(size=(5, n)) + 1j*rng.normal(size=(5, n))
        a = sample(5)
        c = a.conj().T @ a + np.diag([0, 0, 0, 1, 3])
        z = sample(2)
        gaps = np.array([np.nan]*3 + [1., 3.])
        out = schur.compression(z, c @ z, gaps)
        sch = c[:3, :3] - c[:3, 3:] @ np.linalg.solve(c[3:, 3:], c[3:, :3])
        l = z[:3]
        exact = eigvalsh(l.conj().T @ sch @ l, l.conj().T @ l)
        self.assertTrue(np.all(out["lower"] <= exact))
        self.assertTrue(np.all(exact <= out["upper"]))
        self.assertTrue(np.all(np.asarray(out["scalar_lower"]) <= np.array(out["lower"])+1.e-11))
        with self.assertRaises(ValueError):
            schur.compression(z, (c @ z).real, gaps)

    def test_hash_rejection(self):
        with self.assertRaises(ValueError):
            schur.load_fields(Path("does-not-exist.zip"), Path("."))


if __name__ == "__main__":
    unittest.main()
