import unittest

import bressloff_emergence as em
import bressloff_sector_probe as sector
from bressloff_oversample import b, Padded
import numpy as np


class SectorProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op = Padded(b.Hexagon("even", 9, 24), 15)
        cls.ix = np.arange(-4, 4)
        cls.iy = np.arange(-4, 5)

    def test_uniform_unshifted_critical_wave_and_wrong_rate(self):
        a = self.op
        u = np.zeros_like(a.h.mode)
        v = np.zeros((len(self.ix), len(self.iy), a.h.m))
        v[5, 4] = np.linalg.eigh(a.h.local+np.diag(a.h.diag[1, 0]))[1][:, -1]
        result = sector.probe(a, u, (0., 0.), self.ix, self.iy, v, .1)
        self.assertAlmostEqual(result["observed_rate"], .1, places=9)
        self.assertLess(result["finite_difference_residual"], 1.e-9)
        wrong = sector.probe(a, u, (0., 0.), self.ix, self.iy, -7*v, -.1)
        self.assertAlmostEqual(wrong["finite_difference_residual"], .2, places=9)

    def test_thirds_match_direct_tiling(self):
        # A real wave at one phase supplies half the complex coefficient in
        # each of two disjoint sectors of a 3 x 3 periodic supercell.
        a = self.op
        rng = np.random.default_rng(42)
        u = .15*rng.standard_normal(a.h.mode.shape)
        v = rng.standard_normal((len(self.ix), len(self.iy), a.h.m))
        p = 3*a.p
        mask = np.ix_((3*self.ix+1) % p, (3*self.iy-1) % p)
        spectrum = np.zeros((p, p, a.h.m), dtype=complex)
        spectrum[mask] = v
        real = np.fft.ifft2(spectrum, axes=(0, 1), norm="forward").real
        base = np.tile(a.lift(u), (3, 3, 1))
        slope = b.response(base, a.h.bias)[1]
        local, diag = em.build(dict(a.h.c, n=p, cells=3))
        y = slope*real
        lateral = np.fft.irfft2(np.fft.rfft2(y, axes=(0, 1))*diag, s=(p, p), axes=(0, 1))
        rhs = a.mu*(lateral+y@local)-real
        expected = 2*np.fft.fft2(rhs, axes=(0, 1), norm="forward")[mask]
        actual = sector.action(a, u, (1/3, -1/3), self.ix, self.iy, v)
        self.assertLess(np.linalg.norm(actual-expected)/np.linalg.norm(v), 1.e-9)

    def test_self_conjugate_half_phase(self):
        # Recover an unpaired complex envelope even at the Brillouin edge.
        a = self.op
        rng = np.random.default_rng(43)
        u = .12*rng.standard_normal(a.h.mode.shape)
        v = rng.standard_normal((len(self.ix), len(self.iy), a.h.m))
        v0 = np.zeros((a.p, a.p, a.h.m))
        mask = np.ix_(self.ix % a.p, self.iy % a.p)
        v0[mask] = v
        env = np.fft.ifft2(v0, axes=(0, 1), norm="forward")
        y = b.response(a.lift(u), a.h.bias)[1]*env
        f = np.fft.fft2(y, axes=(0, 1), norm="forward")[mask]
        d = np.array([[em.lateral("even", a.h.m, *em.wave(a.h.c, i+.5, j))
                       for j in self.iy] for i in self.ix])
        expected = a.mu*(f@a.h.local+d*f)-v
        actual = sector.action(a, u, (.5, 0.), self.ix, self.iy, v)
        self.assertLess(np.linalg.norm(actual-expected)/np.linalg.norm(v), 1.e-9)

    def test_invalid_inputs(self):
        a = self.op
        u = np.zeros_like(a.h.mode)
        v = np.ones((len(self.ix), len(self.iy), a.h.m))
        for ix, field in ((self.ix, 0*v), (self.ix[:-1], v), (self.ix*2, v)):
            with self.assertRaises(ValueError):
                sector.probe(a, u, (0., 0.), ix, self.iy, field, .1)
        with self.assertRaises(ValueError):
            sector.probe(a, u, (0., 0.), self.ix, self.iy, v, .1+1j)

    def test_tiny_rate_on_nonuniform_background(self):
        # A synthetic gain change preserves the eigenvector and places the
        # rate near zero. No stationary solution is assumed for this unit test.
        from bressloff_sectors import Field, Sector
        op = Padded(self.op.h, 27)
        u = b.even(np.random.default_rng(77).normal(size=op.h.mode.shape))*.2
        shift = (.5, -.25)
        model = Sector(Field(op, u), shift)
        rate, _, v = model.leading()
        for target in (-1.e-8, 1.e-8):
            op.mu = model.mu*(1+target)/(1+rate)
            row = sector.probe(op, u, shift, model.ix, model.iy, v, target)
            self.assertLess(row["rate_error"], 1.e-10)
            self.assertLess(row["finite_difference_residual"], 1.e-9)
            self.assertLess(row["imaginary_residual"], 1.e-10)
