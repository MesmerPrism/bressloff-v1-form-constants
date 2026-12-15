import unittest
from types import SimpleNamespace
import numpy as np

import bressloff_angular_krylov as k


class AngularKrylovTests(unittest.TestCase):
    def test_signed_indices_have_native_shift_edges(self):
        ix = k.sectors.indices(k.N, k.SHIFT[0])
        self.assertEqual(len(ix), k.N)
        self.assertAlmostEqual(float(ix[0]), -121.0)

    def test_toeplitz_real_rfft_matches_direct_convolution(self):
        obj = object.__new__(k.sectors.Field)
        obj.c = np.zeros((5, 5, 2), dtype=float)
        obj.c[0, 0, 0] = 2.
        obj.c[1, 0, 0] = obj.c[-1, 0, 0] = .25
        obj.c[0, 0, 1] = 1.
        obj.cached = None
        size, symbol = obj.symbol((3, 3, 2))
        value = np.arange(18., dtype=float).reshape(3, 3, 2)
        got = np.fft.irfft2(np.fft.rfft2(value.transpose(2, 0, 1), s=size) * symbol, s=size)
        direct = np.zeros((2, 3, 3))
        for channel in range(2):
            direct[channel] = np.fft.ifft2(np.fft.fft2(obj.c[..., channel], s=size) * np.fft.fft2(value[..., channel], s=size)).real[:3, :3]
        np.testing.assert_allclose(got[:, :3, :3], direct, atol=1e-12)

    def test_real_defect_threshold_is_fail_closed(self):
        from unittest.mock import patch
        field = np.zeros((9, 9, 96))
        field[1, 0, 0] = 1e-8
        with patch.multiple(k, N=9, P=27, ORDER=64):
            with self.assertRaisesRegex(ArithmeticError, "inversion defect"):
                k.AngularKrylov(field)

    def test_lightweight_diagonal_is_full_signed(self):
        h = SimpleNamespace(m=k.M, c=dict(angle=120, critical_q=k.Q, scale=1., cells=1))
        ix, iy = k.sectors.indices(k.N, k.SHIFT[0]), k.sectors.indices(k.N, k.SHIFT[1])
        diagonal = k.wider.symbol(h, ix[:3], iy[:4], k.SHIFT, 7)
        self.assertEqual(diagonal.shape, (3, 4, k.M))


if __name__ == "__main__":
    unittest.main()
