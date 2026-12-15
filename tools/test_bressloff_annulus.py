import unittest

import numpy as np
import bressloff_annulus as a


class AnnulusTests(unittest.TestCase):
    def test_compression(self):
        h=a.s.b.Hexagon("even",11,24)
        f=a.s.Field(a.s.op.Padded(h,33),a.s.b.even(np.random.default_rng(42).standard_normal(h.mode.shape)))
        blk=a.Compression(f,(.03,.05))
        self.assertAlmostEqual(np.linalg.norm(blk.st@blk.t.T-np.eye(2)),0.)
        x=blk.project(np.arange(blk.t.shape[1],dtype=float))
        self.assertLess(np.linalg.norm(blk.st@x)/np.linalg.norm(x),1.e-12)
        self.assertLess(np.linalg.norm(blk.st@blk.action(x.reshape(blk.shape)).ravel())/np.linalg.norm(x),1.e-12)

    def test_second_solve(self):
        h=a.s.b.Hexagon("even",11,24)
        f=a.s.Field(a.s.op.Padded(h,33,-.1),a.s.b.even(np.random.default_rng(42).standard_normal(h.mode.shape)))
        blk=a.Compression(f,(0.,0.))
        target=blk.project((f.u-f.u[::-1,::-1]).ravel())
        rhs=target-blk.action(target.reshape(blk.shape)).ravel()
        v,err,n=a.second_solve(blk,rhs)
        self.assertLess(err,1.e-8)
        self.assertLess(np.linalg.norm(target-v),1.e-8)

    def test_derivatives(self):
        h=a.s.b.Hexagon("even",11,24)
        ds=a.higher(h)
        f=a.s.Field(a.s.op.Padded(h,33),a.s.b.even(np.random.default_rng(42).standard_normal(h.mode.shape)))
        x,y=.6,.8
        j=y/np.sqrt(.75)
        step=.005
        def diag(t):
            return a.g.Limit(f,(t*(x+j/2),t*j)).diag
        lo,c,hi=diag(-step),diag(0),diag(step)
        low=a.w.derivatives(h)
        first=x*low[0]+y*low[1]
        second=x*x*low[2]+x*y*low[3]+y*y*low[4]
        for n,val in [(3,(hi-lo-2*step*first)/(2*step**3)),(4,(hi+lo-2*c-2*step**2*second)/(2*step**4))]:
            poly=sum(x**(n-i)*y**i*d for i,d in enumerate(ds[n]))
            np.testing.assert_allclose(poly,val,atol=.0002)

    def test_limit_zero(self):
        norms=dict(w_norm=1.6,v_norm=2.,third=.15,fourth=.25,energy=np.zeros((5,2,2)).tolist())
        left=a.enclosure(norms,0.,False)
        right=a.enclosure(norms,1.e-20,False)
        self.assertAlmostEqual(left["upper_over_r2"],right["upper_over_r2"])
        self.assertLess(left["upper_over_r2"],-.006)
        self.assertLess(a.enclosure(norms,.06,True)["upper_over_r2"],0.)
        with self.assertRaises(ValueError):
            a.enclosure(norms,.08,True)

    def test_archive(self):
        data=a.w.read("annulus")
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertGreater(data["radius"],.009)
        self.assertLessEqual(data["radius"],np.sqrt(.75)*a.RADIUS)
        self.assertLess(data["disk"]["upper_over_r2"],0.)
        self.assertTrue(data["full_hexagon"])
        self.assertLess(data["corners"]["upper_over_r2"],0.)
        self.assertLess(data["independent"]["upper_over_r2"],0.)
        self.assertEqual(len(data["vertices"]),3)
        replay=a.assemble(data["vertices"],data["norms"],data["errors"],data["field_difference"])
        self.assertAlmostEqual(data["disk"]["upper_over_r2"],replay["disk"]["upper_over_r2"])
        with self.assertRaises(ValueError):
            a.assemble(data["vertices"][:2],data["norms"],data["errors"],data["field_difference"])
        with self.assertRaises(ValueError):
            a.assemble(data["vertices"],dict(data["norms"],pencil_error=.01),data["errors"],data["field_difference"])
