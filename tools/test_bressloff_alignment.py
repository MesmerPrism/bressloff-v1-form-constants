import unittest

import bressloff_alignment as study
import numpy as np


class AlignmentTest(unittest.TestCase):
    def test_six_distinct_pairs_preserve_geometry(self):
        c = study.domain("odd", 9, .95)
        seen = set()
        for modes, axes in study.frames():
            self.assertEqual(len(set(axes)),24)
            seen.add(tuple(tuple(k if k[0]>0 or (not k[0] and k[1]>0) else -k) for k in modes))
            a,b = [np.array(study.em.wave(c,*k)) for k in modes]
            self.assertAlmostEqual(np.linalg.norm(a)/c["critical_q"],1/.95)
            self.assertAlmostEqual(a@b/np.linalg.norm(a)/np.linalg.norm(b),2/np.sqrt(7))
        self.assertEqual(len(seen),6)

    def test_recover_reflected_and_translated_waves(self):
        def pattern(x,y,t):
            return (np.cos(x)*np.cos(2*t)+.85*np.cos(y)*np.sin(2*t)
                    +.03*np.cos(2*x-y)*np.sin(4*t))
        x,y = np.indices((15,15))[...,None]*2*np.pi/15
        t = np.arange(24)*np.pi/24
        reference = pattern(x,y,t)
        # Reflection in the horizontal axis sends (i,j) to (i-j,-j).
        x,y = np.indices((27,27))[...,None]*2*np.pi/27
        field = pattern(-3*y+.37,2*x-y-1.42,-t)
        metrics,target = study.align(field,reference,reference)
        self.assertLess(metrics["relative_l2"],1.e-12)
        np.testing.assert_allclose(target,field,atol=1.e-12)
        altered,_ = study.align(2*field,reference,reference)
        self.assertAlmostEqual(altered["relative_l2"],.5)
        disturbed,_ = study.align(field+.2*np.sin(x),reference,reference)
        self.assertGreater(disturbed["relative_l2"],.1)

    def test_full_field_equation(self):
        c = study.domain("odd",13,.95)
        reference,err = study.stationary("odd",19)
        self.assertLess(err,5.e-12)
        modes,axes = next(study.frames())
        u = study.evaluate(reference,39,modes,axes,[0.,0.])
        self.assertGreater(np.std(u),.05)
        self.assertLess(study.match.residual(u,study.em.build(c),
                        c["critical_mu"]*(1+study.em.EPS)),.001)

    def test_empty_field_has_no_phase(self):
        with self.assertRaises(ValueError):
            study.align(np.zeros((27,27,24)),np.ones((15,15,24)),np.ones((15,15,24)))
