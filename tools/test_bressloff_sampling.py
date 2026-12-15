import unittest

import bressloff_sampling as grid
import numpy as np


class SamplingTest(unittest.TestCase):
    def test_constant_field_and_axial_rotation(self):
        for m in (8,12,24):
            dc, a, b, neg = grid.continuous(m, [(0,0),(5,0),(0,5),(-5,0)])
            np.testing.assert_allclose(dc,grid.dc_integral(),atol=2e-14)
            np.testing.assert_allclose(a,np.roll(b,m//2),atol=2e-14)
            np.testing.assert_allclose(a,neg,atol=2e-14)

    def test_constant_correction(self):
        sampled = np.array([[.4,.8],[.9,.7]])
        delta = grid.balance(sampled, .25)
        np.testing.assert_allclose(delta[0],.25)
        np.testing.assert_allclose(delta[1]-delta[0],sampled[1]-sampled[0])

    def test_mean_and_slope(self):
        u = np.linspace(-3.,3.,100)
        np.testing.assert_allclose(grid.stencil.sigmoid(u)[0],(1+np.tanh(u))/2,atol=1e-14)
