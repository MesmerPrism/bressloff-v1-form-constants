import unittest

import numpy as np
from bressloff_stencil import blocks, linear, sigmoid, summary


class StencilTest(unittest.TestCase):
    def test_slope_and_clipping(self):
        y,d=sigmoid(np.array([-6.,0.,6.]))
        np.testing.assert_array_equal(y,[0.,.5,1.])
        np.testing.assert_array_equal(d,[0.,.5,0.])

    def test_stencil_fourier(self):
        spec=dict(n=8,m=2,angular=[1.,2.,2.,1.],beta=2.,
                  offsets=[[[1,0,1.],[7,0,1.]],[[0,1,1.],[0,7,1.]]])
        k=blocks(spec)
        np.testing.assert_allclose(k[0,0],[[4.,1.],[1.,4.]])
        np.testing.assert_allclose(k[4,0],[[-4.,1.],[1.,4.]])
        row=linear(k,1.,np.zeros(2))
        self.assertAlmostEqual(row["uniform"],1.5)
        self.assertGreater(row["rate"],0)

    def test_noise_summary_excludes_uniform_orientation(self):
        field=np.ones((8,8,2))
        field[:,:,1]=3
        self.assertEqual(summary(field)["rms"],0)
        field[:,:,0]+=np.cos(np.arange(8)*np.pi/2)
        self.assertAlmostEqual(summary(field)["rms"],.5)
        self.assertEqual(summary(field)["mode"],[0,2])
