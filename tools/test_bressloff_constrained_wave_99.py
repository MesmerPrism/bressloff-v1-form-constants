import os
import tempfile
import unittest
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

import bressloff_constrained_wave_99 as cw


class FineWaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ov = cw.base.backend()
        cls.h = cls.ov.b.Hexagon("even", 99, 48)

    def test_projection_preserves_other_spatial_and_angular_modes(self):
        n, m = 99, 48
        x = 2 * np.pi * np.arange(n)[:, None] / n
        y = 2 * np.pi * np.arange(n)[None, :] / n
        theta = 2 * np.pi * np.arange(m) / m
        field = (0.4 + 0.2 * np.cos(2 * x) + 0.1 * np.cos(x + y))[:, :, None]
        field = field + 0.3 * np.sin(theta)[None, None, :]
        projected = cw.project(field, self.ov)
        z = np.fft.fft2(projected, axes=(0, 1))
        self.assertGreater(np.max(np.abs(z[1, 1])), 1e-8)
        self.assertGreater(np.max(np.abs(z[2, 0])), 1e-8)
        self.assertGreater(float(np.max(np.abs(projected.mean(axis=(0, 1))))), 0.1)

    def test_target_bins_drop_and_projection_is_square(self):
        rng = np.random.default_rng(99)
        field = rng.normal(size=(99, 99, 48))
        p = cw.project(field, self.ov)
        z = np.fft.fft2(p, axes=(0, 1))
        self.assertLess(float(np.max(np.abs(z[1, 0]))), 1e-11)
        self.assertLess(float(np.max(np.abs(z[-1, 0]))), 1e-11)
        self.assertTrue(np.allclose(cw.project(p, self.ov), p, atol=1e-12))

    def test_common_power_and_cosine_helpers_at_n99(self):
        n, m = 99, 48
        x = 2 * np.pi * np.arange(n)[:, None] / n
        theta = 2 * np.pi * np.arange(m) / m
        source = np.cos(x)[:, :, None] * np.cos(4 * theta)[None, None, :]
        forcing = cw.base.cosine_forcing(source)
        self.assertEqual(forcing.shape, source.shape)
        power = cw.base.angular_power(forcing)
        self.assertAlmostEqual(power["sum_power"], power["mean_c_squared"], places=14)
        self.assertGreater(power["fractions"][4], 0.999999999)

    def test_preconditioner_matvec_and_manufactured_gmres(self):
        field = np.zeros((99, 99, 48))
        seen = []

        class Preconditioner:
            def matvec(self, vector):
                seen.append((vector.ndim, vector.size))
                return vector

        with tempfile.TemporaryDirectory() as folder:
            value = np.ones_like(field)
            result = cw.projected_preconditioner(value.ravel(), field, self.ov,
                                                 Path(folder), Preconditioner())
        self.assertEqual(seen, [(1, field.size)])
        self.assertTrue(np.allclose(result, value.ravel()))
        p = np.diag([1.0, 0.0, 1.0])
        a = np.diag([2.0, 1.0, 3.0])
        op = lambda v: (p @ a @ p + np.eye(3) - p) @ v
        rhs = np.array([2.0, 4.0, 6.0])
        solution, status = gmres(LinearOperator((3, 3), matvec=op), rhs,
                                 atol=1e-13, rtol=1e-12, restart=3, maxiter=2)
        self.assertEqual(status, 0)
        self.assertTrue(np.allclose(op(solution), rhs, atol=1e-11))

    def test_paths_and_pause_guard(self):
        root, data = Path("bundle"), Path("run1")
        source, seed, canonical = cw.input_paths(root, data)
        self.assertEqual(source, root / cw.SOURCE_REL)
        self.assertEqual(seed, root / cw.SEED_REL)
        self.assertEqual(canonical, data / cw.CANONICAL_REL)
        with tempfile.TemporaryDirectory() as folder:
            pause_root = Path(folder)
            (pause_root / "Figure38-125").mkdir()
            (pause_root / "Figure38-125" / "PAUSE").touch()
            with self.assertRaises(RuntimeError):
                cw.require_no_pause(pause_root)


if __name__ == "__main__":
    unittest.main()
