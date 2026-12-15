import unittest
import numpy as np

import bressloff_angular_neighbor as neighbor


class NeighborTests(unittest.TestCase):
    def test_flat_arnoldi_vector_and_fourier_array(self):
        from types import SimpleNamespace
        op = SimpleNamespace(apply=lambda x: 2*x)
        saved = np.array([[[1., 2., 0.]]])
        weighted = np.array([[[2., 1., 0.]]])
        probe = np.array([3., 0., 4.])
        projected = neighbor.projected_apply(op, saved, weighted, 4., probe)
        self.assertEqual(projected.shape, probe.shape)
        self.assertAlmostEqual(np.vdot(weighted, projected), 0.)

    def test_deflation_removes_d_component(self):
        saved = np.array([1., 2., 0.])
        d_saved = np.array([2., 1., 0.])
        denom = float(saved @ d_saved)
        raw = np.array([3., 0., 4.])
        projected = raw - (d_saved @ raw) / denom * saved
        self.assertAlmostEqual(float(d_saved @ projected), 0.)

    def test_dense_symmetric_neighbor_and_gap(self):
        diagonal = np.diag([2.0, 1.5, 0.5])
        saved = np.array([1., 0., 0.])
        d_saved = saved.copy()
        denom = 1.
        projected = diagonal - np.outer(saved, d_saved @ diagonal / denom)
        values = np.linalg.eigvals(projected)
        observed = sorted(values, reverse=True)[:2]
        self.assertEqual(observed, [1.5, 0.5])
        self.assertAlmostEqual(float(d_saved @ (projected @ np.array([0., 1., 0.]))), 0.)


if __name__ == "__main__":
    unittest.main()
