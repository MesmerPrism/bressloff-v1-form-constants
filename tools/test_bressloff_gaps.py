import unittest

import numpy as np
import bressloff_gaps as g


class GapsTests(unittest.TestCase):
    def test_limit(self):
        h=g.s.b.Hexagon("even",11,24)
        a=g.s.op.Padded(h,33)
        f=g.s.Field(a,g.s.b.even(np.random.default_rng(42).standard_normal(h.mode.shape)))
        edge=g.Limit(f,(.5,-.5))
        nearby=g.s.Sector(f,(.5-1.e-10,-.5+1.e-10))
        self.assertEqual(edge.shape,(11,11,24))
        self.assertEqual(g.s.Sector(f,(.5,-.5)).shape,(12,12,24))
        np.testing.assert_allclose(edge.diag,nearby.diag,atol=1.e-10)
        self.assertEqual(len(g.EDGES),16)
        self.assertEqual(len(set(g.EDGES)),16)

    def test_graph(self):
        x=g.graph_bound(dict(velocity=.08,quadratic_residual=.2,correctors=3.,
            translation_error=5.e-11,solve_error=1.e-12,pinning=1.5e-12,
            curvature=-.0064),2.e-5,.004)
        self.assertLess(x["upper_over_r2"],0.)
        with self.assertRaises(ValueError):
            g.graph_bound(dict(velocity=.08),1.e-5,.1)

    def test_triangle(self):
        pts=np.array([[0,0],[1,0],[.5,np.sqrt(.75)]])
        bounds=g.partition(pts,np.full(3,-.15),1.,6)
        self.assertLess(bounds["negative"],1.)
        self.assertGreater(bounds["negative"],.7)
        self.assertLessEqual(bounds["negative"],1.-np.pi*(1/3-.3)/np.sqrt(.1875))
        self.assertTrue(bounds["maximum"]>=1/6-.15-1.e-12)
        self.assertAlmostEqual(g.partition(pts,np.full(3,-.18),1.,3)["negative"],1.)
        self.assertEqual(g.partition(pts,np.ones(3),1.,3)["negative"],0.)

    def test_archived(self):
        data=g.w.read("gaps")
        self.assertEqual(len(data["rows"]),52)
        self.assertTrue(all(r["sign"]=="negative" for r in data["rows"]))
        self.assertFalse(data["calibration_claim_allowed"])
        replay=g.assemble(data["rows"],data["graph"])
        for expected,current in zip(data["coverage"],replay["coverage"],strict=True):
            self.assertAlmostEqual(expected["negative"],current["negative"],delta=2.e-4)
        self.assertGreater(replay["coverage"][-1]["negative"],replay["coverage"][0]["negative"])
        self.assertTrue(all(b["upper_over_r2"]<0 for b in replay["bands"]))
        with self.assertRaises(ValueError):
            g.assemble(data["rows"][:-1],data["graph"])
        with self.assertRaises(ArithmeticError):
            g.assemble(data["rows"],dict(data["graph"],velocity=.12))

    def test_curvature(self):
        t=np.linspace(-4,4,8193)
        z=t*t
        f=.2*((z-1)*np.exp(-.5*z)+(9-81*z)*np.exp(-4.5*z))
        self.assertGreaterEqual(f.min(),-g.curvature()["scalar"])

    def test_negative_interior_points(self):
        # A simple concave quadratic is exactly reconstructed by the interpolant.
        xy=np.array([[0.,0.],[1,0],[1,1],[0,1],[.5,.5]])
        v=.08-.5*np.sum((xy-.5)**2,axis=1)
        p=g.partition(xy,v,1.,7)
        self.assertLessEqual(p["negative"],1-np.pi*.16+1.e-10)
        self.assertGreaterEqual(p["negative"],1-np.pi*.16-.03)
