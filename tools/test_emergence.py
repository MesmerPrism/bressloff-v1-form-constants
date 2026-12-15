import unittest

import numpy as np
from bressloff_emergence import symbol, critical, build, classify, run, step, setup


class EmergenceTest(unittest.TestCase):
    def test_bulk_threshold(self):
        q,mu=critical("bulk",1)
        self.assertAlmostEqual(q,.996,places=2)
        self.assertAlmostEqual(mu,.9085,places=3)

    def test_parity_and_rotation(self):
        for kind,index in (("odd",1),("even",0)):
            q,mu=critical(kind,24)
            x=symbol(kind,24,q,0.)
            y=symbol(kind,24,0.,q)
            np.testing.assert_allclose(y,np.roll(x,(12,12),axis=(0,1)),atol=1e-10)
            v=np.linalg.eigh(x)[1][:,-1]
            ang=np.arange(24)*np.pi/12
            self.assertGreater(abs(v @ [np.cos(ang),np.sin(ang)][index]),3.3)
            self.assertAlmostEqual(mu*np.linalg.eigvalsh(x)[-1],1.)

    def test_patterns(self):
        self.assertEqual(classify([1,.01],90),"roll")
        self.assertEqual(classify([1,.99],90),"square")
        self.assertEqual(classify([1,.99],45),"rhombus")
        self.assertEqual(classify([1,.99,.97],120),"hexagonal")
        self.assertEqual(classify([1,.6,.01],120),"mixed")

    def test_full_growth(self):
        c=setup("odd",90,n=10,m=24)
        for eps in [-.02,.02]:
            results=run(c,eps,[5],end=32)
            self.assertAlmostEqual(results[0]["early_rate"],eps,places=4)
            self.assertEqual(results,run(c,eps,[5],end=32))

    def test_no_forcing(self):
        c=setup("even",120)
        k=build(c)
        u=np.zeros((1,c["n"],c["n"],c["m"]))
        np.testing.assert_array_equal(step(u,k,1.,.5,.1),u)
