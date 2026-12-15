import unittest

import numpy as np
from scipy.fft import fft2
import bressloff_frozen_transfer as f


class TransferTests(unittest.TestCase):
    def test_signed_mode(self):
        v = np.zeros((5, 5), complex)
        v[0, 3] = 2j
        z = f.embed(v, 9)
        self.assertEqual(z[-2, 1], 2j)
        self.assertEqual(np.count_nonzero(z), 1)
        with self.assertRaises(ValueError):
            f.embed(v, 4)

    def test_direct_uncompressed_grid(self):
        u = np.zeros((3, 3, 2))
        u[..., 0] = np.cos(2*np.pi*np.arange(3)[:, None]/3)
        v = np.zeros_like(u)
        v[0, 2] = [.4, .7]
        diag = np.arange(50).reshape(5, 5, 2)/50
        local = np.array([[.4, .1], [.1, -.2]])
        low, full = f.measure(u, v, diag, local)
        grid = np.arange(15)*2*np.pi/15
        test = np.exp(1j*(grid[None,:]-grid[:,None]))[...,None]*np.array([.4,.7])
        field = np.zeros_like(test.real)
        field[..., 0] = np.cos(grid[:,None])
        z = f.response(field,f.BIAS)[1]*test
        den = np.sum((z.conj()*test).real)/225
        coeff = np.fft.fftshift(fft2(z,axes=(0,1),norm="forward"),axes=(0,1))
        d = np.fft.fftshift(diag,axes=(0,1))
        for w, row in ((1,low),(2,full)):
            section = coeff[7-w:8+w,7-w:8+w]
            term = section@local + section*d[2-w:3+w,2-w:3+w]
            expected = f.MU*np.vdot(section,term).real/den-1
            self.assertAlmostEqual(expected, row["quotient"], places=13)
            self.assertAlmostEqual(den, row["denominator"], places=13)
        self.assertGreater(abs(full["quotient"]-low["quotient"]),1e-6)

    def test_zero_direction_rejected(self):
        with self.assertRaises(ArithmeticError):
            f.measure(np.zeros((3,3,1)),np.zeros((3,3,1)),np.ones((5,5,1)),np.eye(1))
