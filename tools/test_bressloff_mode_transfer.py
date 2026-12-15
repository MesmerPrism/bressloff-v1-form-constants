import unittest

import numpy as np
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from scipy.signal import resample
from scipy.special import roots_legendre

import bressloff_mode_transfer as study


class ModeTransferTests(unittest.TestCase):
    def test_explicit_quadrature_on_a_second_angular_grid(self):
        for m in (96,120):
            u = np.zeros((45,45,m))
            v = np.zeros_like(u)
            v[22,22,0] = 1.
            result = study.assess(u,v,1e-12,order=1100)
            self.assertEqual(result["aperture_nodes"],1100)
            self.assertEqual(result["m"],m)
            self.assertAlmostEqual(result["metric_norm_sq"],1.,places=13)
            self.assertGreaterEqual(result["transferred_radius"],1e-12)
            with self.assertRaises(ValueError):
                study.assess(u,v,1e-12,order=0)

    def test_signed_convolution_for_asymmetric_slope(self):
        for n in (7, 9):
            rng = np.random.default_rng(n)
            u = .15 * rng.normal(size=(n, n))
            v = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
            for factor in (3, 10):
                p = factor*n
                coeff = study.slope_coefficients(u, factor)
                physical = ifft2(ifftshift(v), norm="forward")
                def lift(a):
                    return resample(resample(a, p, axis=0), p, axis=1)
                x = lift(u)
                slope = 1 / ((1 - .01**2)*np.cosh(x-np.arctanh(.01))**2)
                k = np.arange(-(n//2), n//2+1)
                expected = fft2(slope*lift(physical), norm="forward")[np.ix_(k, k)]
                np.testing.assert_allclose(study.multiply(coeff, v), expected, atol=6e-14, rtol=0.)

    def test_alias_majorizes_sum_of_folded_coefficients(self):
        h, n, p = .32, 7, 25
        k = np.arange(-100, 101)
        selected = np.abs((k+p//2)%p-p//2) <= n-1
        tail = selected & (np.abs(k) >= p-n+1)
        total = np.sum(np.exp(-h*np.abs(k[:,None])-h*np.abs(k[None,:])) *
                       (selected[:,None] & selected[None,:]) * (tail[:,None] | tail[None,:]))
        self.assertGreaterEqual(study.alias_tail(n, p, h, 1.), total)
        with self.assertRaises(ValueError):
            study.alias_tail(n, 2*n-2, h, 1.)

    def test_radius_envelope(self):
        for r in (0., 4., 13., 23.):
            def evaluated(m):
                x,w = roots_legendre(m)
                t = r*np.cos(.85 + x*np.pi/3)
                return .1*w@(np.exp(-.5*t*t)-np.exp(-4.5*t*t))
            self.assertLessEqual(abs(evaluated(160)-evaluated(500)),
                                 study.aperture_bound(np.array([r]),160)[0]+3e-14)

    def test_inner_product_residual_enclosure(self):
        # The exact norm ratio of perturbed positive metrics is at most
        # sqrt((1+epsilon/a)/(1-epsilon/a)).
        rng = np.random.default_rng(42)
        v, r = rng.normal(size=(2, 20))
        s = np.linspace(.6, 1., 20)
        t = s + .01*np.sin(np.arange(20))
        def ratio(d):
            return np.sqrt(np.dot(d,r*r)/np.dot(d,v*v))
        self.assertLessEqual(ratio(t), study.transfer_radius(ratio(s), .6, .01, 0., 1.))
        with self.assertRaises(ValueError):
            study.transfer_radius(.1, .6, .6, 0., 1.)
