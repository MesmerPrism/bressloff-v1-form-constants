import unittest

import numpy as np
from scipy.fft import fft2, ifft2
import bressloff_sectors as s


class SectorTests(unittest.TestCase):
    def test_complete_repetitions(self):
        for limit in (2,3,4):
            cases=s.complete(limit)
            self.assertEqual(len(list(cases)),(limit**2+(4 if limit%2==0 else 1))//2-1)

    def test_exact_convolution(self):
        h=s.b.Hexagon("even",15,24)
        a=s.op.Padded(h,45)
        u=s.b.even(np.random.default_rng(42).normal(size=h.mode.shape))
        z=s.Field(a,u)
        for q in ((.5,0),(.5,.5),(.25,-.25),(0.,0.)):
            b=s.Sector(z,q)
            rng=np.random.default_rng(4)
            v=rng.normal(size=b.shape)
            mask=np.ix_(b.ix,b.iy)
            full=np.zeros_like(z.slope)
            full[mask]=v
            y=fft2(z.slope*ifft2(full,axes=(0,1)),axes=(0,1))[mask]
            np.testing.assert_allclose(b.multiply(v),y,atol=2.e-14)
            np.testing.assert_allclose(b.action(v),a.mu*(y@h.local+y*b.diag),atol=2.e-14)
            self.assertEqual(b.shape[:2],tuple(15+int(abs(x)==.5) for x in q))

    def test_reference_rate(self):
        h=s.b.Hexagon("even",11,24)
        a=s.op.Padded(h,33)
        u=s.b.even(np.random.default_rng(27).normal(size=h.mode.shape))
        blk=s.Sector(s.Field(a,u),(.5,0.))
        rate,err,v=blk.leading()
        from bressloff_double import Half
        ref=Half(a,u).leading()[0]
        self.assertAlmostEqual(rate,ref,places=9)
        self.assertLess(err,1.e-9)

    def test_repetition_accounting(self):
        self.assertEqual(len(s.SHORT),13)
        self.assertEqual(len(s.LONG),15)
        self.assertEqual(s.residue(4,2,2),(2,1,1))
        self.assertEqual(s.residue(3,2,1),(3,1,-1))
        for d in (2,3,4):
            self.assertEqual(sum(1 if (2*i)%m==(2*j)%m==0 else 2
                                 for m,i,j in s.complete(d)), d*d-1)
        with self.assertRaises(ValueError):
            s.residue(3,0,3)
        with self.assertRaises(ValueError):
            s.summary([])

    def test_release(self):
        import json
        report=json.loads((s.b.ROOT/"reports/bressloff-sectors.json").read_bytes())
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(report,s.summary(report["rows"]))
        self.assertEqual(len(report["groups"]),14)
        self.assertEqual(len(report["rows"]),64)
        self.assertLess(report["double_rate_error"],1.e-9)
        for group in report["groups"]:
            self.assertEqual(group["tested"],{2:3,3:4,4:9}.get(group["period"],5))
        with self.assertRaises(ValueError):
            s.summary(report["rows"]+[report["rows"][0]])
        bad=dict(report["rows"][0],rate=float("nan"))
        with self.assertRaises(ValueError):
            s.summary([bad]+report["rows"][1:])
