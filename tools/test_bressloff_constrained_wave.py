import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

import bressloff_constrained_wave as cw


class WaveProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ov = cw.backend()

    def test_allowed_spatial_and_angular_modes_survive(self):
        n, m = 45, 48
        x = 2 * np.pi * np.arange(n)[:, None] / n
        y = 2 * np.pi * np.arange(n)[None, :] / n
        theta = 2 * np.pi * np.arange(m) / m
        field = (0.7 + 0.2 * np.cos(2 * x) + 0.1 * np.cos(x + y))[:, :, None]
        field = field + 0.3 * np.sin(theta)[None, None, :]
        projected = cw.project(field, self.ov)
        self.assertGreater(np.linalg.norm(projected), 0.0)
        self.assertGreater(np.linalg.norm(projected.mean(axis=(0, 1)) - 0.7), 0.0)
        self.assertGreater(np.linalg.norm(projected.mean(axis=(0, 1)) - projected.mean()), 0.0)

    def test_only_plus_minus_one_zero_y_bins_are_dropped(self):
        n, m = 45, 48
        x = 2 * np.pi * np.arange(n)[:, None] / n
        y = 2 * np.pi * np.arange(n)[None, :] / n
        field = (np.cos(x) + np.cos(x + y) + np.cos(2 * x))[:, :, None] * np.ones((1, 1, m))
        projected = cw.project(field, self.ov)
        z = np.fft.fft2(projected, axes=(0, 1))
        self.assertLess(np.max(np.abs(z[1, 0])), 1e-12)
        self.assertLess(np.max(np.abs(z[-1, 0])), 1e-12)
        self.assertGreater(np.max(np.abs(z[1, 1])), 1e-8)
        self.assertGreater(np.max(np.abs(z[2, 0])), 1e-8)

    def test_projection_is_square_and_complement_is_identity(self):
        rng = np.random.default_rng(125)
        field = rng.normal(size=(45, 45, 48))
        p = cw.project(field, self.ov)
        self.assertTrue(np.allclose(cw.project(p, self.ov), p, atol=1e-12))
        self.assertTrue(np.allclose(cw.project(field - p, self.ov), 0.0, atol=1e-12))

    def test_angular_sine_on_spatially_even_data_survives(self):
        theta = 2 * np.pi * np.arange(48) / 48
        field = np.ones((45, 45, 1)) * np.sin(theta)[None, None, :]
        projected = cw.project(field, self.ov)
        self.assertGreater(float(np.max(np.abs(projected))), 0.1)
        self.assertTrue(np.allclose(projected, field, atol=1e-12))

    def test_projected_action_and_preconditioner_identity_complement(self):
        rng = np.random.default_rng(7)
        field = rng.normal(size=(45, 45, 48))
        value = rng.normal(size=field.shape)
        p = cw.project(value, self.ov)
        identity = lambda v: v
        projected = cw.project(identity(p), self.ov) + (value - p)
        self.assertTrue(np.allclose(projected, value, atol=1e-12))
        preconditioned = cw.project(identity(p), self.ov) + (value - p)
        self.assertTrue(np.allclose(preconditioned, value, atol=1e-12))

    def test_preconditioner_receives_flat_matvec_input(self):
        rng = np.random.default_rng(9)
        field = rng.normal(size=(45, 45, 48))
        value = rng.normal(size=field.shape)
        seen = []

        class Preconditioner:
            def matvec(self, vector):
                seen.append(vector.ndim)
                return vector

        with tempfile.TemporaryDirectory() as folder:
            result = cw.projected_preconditioner(value.ravel(), field, self.ov,
                                                 Path(folder), Preconditioner())
        self.assertEqual(seen, [1])
        self.assertTrue(np.allclose(result, value.ravel(), atol=1e-12))

    def test_cosine_shape_and_k2_angular_power_parseval(self):
        n, m = 45, 48
        x = 2 * np.pi * np.arange(n)[:, None] / n
        theta = 2 * np.pi * np.arange(m) / m
        source = np.cos(x)[:, :, None] * np.cos(4 * theta)[None, None, :]
        forcing = cw.cosine_forcing(source)
        self.assertEqual(forcing.shape, source.shape)
        power = cw.angular_power(forcing)
        self.assertAlmostEqual(power["sum_power"], power["mean_c_squared"], places=14)
        self.assertGreater(power["fractions"][4], 0.999999999)
        self.assertAlmostEqual(sum(power["fractions"]), 1.0, places=12)

    def test_root_and_data_root_paths_are_separate(self):
        root = Path("bundle")
        data_root = Path("run1")
        source, seed, canonical = cw.input_paths(root, data_root)
        self.assertEqual(source, root / cw.SOURCE_REL)
        self.assertEqual(seed, root / cw.SEED_REL)
        self.assertEqual(canonical, data_root / cw.CANONICAL_REL)

    def test_manufactured_projected_gmres(self):
        p = np.diag([1.0, 1.0, 0.0, 1.0])
        a = np.diag([2.0, 3.0, 1.0, 4.0])
        op = lambda value: (p @ a @ p + (np.eye(4) - p)) @ value
        rhs = np.array([1.0, -2.0, 0.5, 3.0])
        solution, status = gmres(LinearOperator((4, 4), matvec=op), rhs,
                                 restart=4, maxiter=2, atol=1e-13, rtol=1e-12)
        self.assertEqual(status, 0)
        self.assertTrue(np.allclose(op(solution), rhs, atol=1e-11))

    def test_pause_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "Figure38-124").mkdir()
            (root / "Figure38-124" / "PAUSE").touch()
            with self.assertRaises(RuntimeError):
                cw.require_no_pause(root)


if __name__ == "__main__":
    unittest.main()
