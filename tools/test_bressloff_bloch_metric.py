import unittest

import numpy as np
from scipy.special import roots_legendre
from scipy.fft import fft2, ifft2, fftshift, ifftshift

import bressloff_angular_rate as rate


class BlochMetricTests(unittest.TestCase):
    def test_toeplitz_jacobian_matches_streamed_physical_action(self):
        from unittest.mock import patch
        import bressloff_angular_krylov as krylov
        n = 9
        rng = np.random.default_rng(42)
        field = .05*rng.standard_normal((n,n,96))
        idx = (-np.arange(n)) % n
        field = .5*(field+field[idx][:,idx])
        v = rng.standard_normal(field.shape)
        with patch.multiple(krylov,N=n,P=3*n,ORDER=64):
            op = krylov.AngularKrylov(field)
            image = op.apply(v.ravel()).reshape(v.shape)
        physical = ifft2(ifftshift(v,axes=(0,1)),axes=(0,1),norm="forward")
        jv = rate.StreamedOperator(field,order=64).apply(physical)
        jv = fftshift(fft2(jv,axes=(0,1),norm="forward"),axes=(0,1))
        np.testing.assert_allclose(image-op.identity_shift*v,jv,atol=2e-13,rtol=0.)

    def test_signed_oblique_symbol_matches_direct_quadrature(self):
        diag = rate.make_diagonal(9,96,rate.Q,rate.SHIFT,64)
        t,w = roots_legendre(64)
        for i,j in [(-2,-1),(2,1),(-1,2),(0,-1)]:
            a,b = i+rate.SHIFT[0],j+rate.SHIFT[1]
            angle = np.pi*(np.arange(96)[:,None]/96+t/3)
            d = .5*(rate.Q*((a-.5*b)*np.cos(angle)+np.sqrt(.75)*b*np.sin(angle)))**2
            expected = .1*((np.exp(-d)-np.exp(-9*d))@w)
            np.testing.assert_allclose(diag[i,j],expected,atol=2e-14,rtol=0.)

    def test_slope_weighted_projection(self):
        field = .05*np.random.default_rng(42).standard_normal((9,9,96))
        op = rate.StreamedOperator(field, order=64)
        result = rate.trial(field,op)
        basis = [rate.derivative(field,i).real for i in range(2)]
        slope = rate.response(rate.spatial_lift(field,27),rate.BIAS)[1]
        lifted = [rate.spatial_lift(u,27) for u in basis]
        gram = [[np.vdot(a,slope*b)/9 for b in lifted] for a in lifted]
        np.testing.assert_allclose(result["translation_basis_gram"],gram,rtol=1.e-11,atol=1.e-11)
        candidate = sum(complex(*c)*t for c,t in zip(result["candidate_coefficients"],basis))
        val = complex(*result["trial_rate"])
        self.assertAlmostEqual(result["trial_residual"],op.residual(candidate,val),places=11)
