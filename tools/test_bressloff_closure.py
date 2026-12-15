import unittest

import numpy as np
import bressloff_closure as c


class ClosureTests(unittest.TestCase):
    def test_radius(self):
        for lo,hi in [(0,.45),(.4,1.3),(1.2,2),(4,9)]:
            v=c.curve_ceiling(lo,hi)
            u=np.linspace(lo,hi,400)**2
            actual=.2*((1-u)*np.exp(-.5*u)+(81*u-9)*np.exp(-4.5*u))
            self.assertLessEqual(actual.max(),v+1.e-12)

    def test_kernel(self):
        xy=np.array([[.13,.37],[-.04,.15]])
        r=c.low(xy)
        h=c.s.b.Hexagon("even",11,48)
        for i,k in enumerate(c.STAR):
            for j,u in enumerate(xy):
                x,y=h.c["critical_q"]*(u+k)
                np.testing.assert_allclose(r[j].reshape(-1,48)[i],
                    c.s.lateral("even",48,x,y),atol=2.e-15)

    def test_tail_and_transfer(self):
        bound=c.far_bound()
        self.assertLess(bound["bound"],.13)
        t=c.budgets(dict(minimum=.64,coefficient_sum=1.5e-8))
        self.assertLess(t["change"],1.e-6)
        with self.assertRaises(ValueError):
            c.budgets(dict(minimum=.20,coefficient_sum=1.5e-8))

    def test_area_accounting(self):
        xy=np.array([[.5,.5],[.5,-.5],[-.5,-.5],[-.5,.5],[0,0]])@c.BASIS
        z=np.array([-.02,-.02,-.02,-.02,-.001])
        parts=list(c.pieces(xy,z,depth=1))
        self.assertAlmostEqual(sum(a.sum() for _,a,_,_ in parts),1.)
        self.assertTrue(any(max(v)>0 for _,a,v,_ in parts if len(a)))

    def test_interpolation_against_independent_rayleigh_quotients(self):
        # A single diagonal component is a Rayleigh quotient. Exercise both
        # low and omitted components on a mixed set of child triangles.
        xy=np.array([[.5,.5],[.5,-.5],[-.5,-.5],[-.5,.5],[.05,.08]])@c.BASIS
        for lattice,angle in [((0,0),12),((3,1),41),((-17,26),8)]:
            def diagonal(points):
                return np.array([c.s.lateral("even",48,*(c.Q*(u+lattice@c.BASIS)))[angle]
                                 for u in points])
            z=diagonal(xy)-.01
            for loc,_,bounds,_ in c.pieces(xy,z,depth=2,far=c.FAR):
                if len(loc):
                    actual=diagonal(loc.mean(axis=1))-.01
                    self.assertTrue(np.all(actual<=bounds+1.e-13))

    def test_edge_limit_requires_correct_expanded_axis(self):
        d=c.w.read("closure")
        with self.assertRaises(ValueError):
            c.edges(d["corners"][::-1])
        d["corners"][0]["shape"]=[100,100,48]
        with self.assertRaises(ValueError):
            c.edges(d["corners"])

    def test_archive(self):
        d=c.w.read("closure")
        replay=c.assemble(d["rows"],d["corners"],d["transfer"])
        self.assertEqual(replay["outer"]["unresolved"],0.)
        self.assertAlmostEqual(replay["outer"]["upper"],d["outer"]["upper"],places=11)
        self.assertAlmostEqual(replay["edges"]["upper"],d["edges"]["upper"])
        self.assertEqual(replay["vertices"],294)
        self.assertFalse(d["calibration_claim_allowed"])
        self.assertEqual(len(d["rows"]),len(c.PAIRS))
        self.assertEqual(len(d["corners"]),2)
        self.assertTrue(all(r["sign"]=="negative" for r in d["rows"]+d["corners"]))
        self.assertLess(d["edges"]["upper"],0.)
        self.assertLess(d["outer"]["upper"],0.)
        self.assertAlmostEqual(d["outer"]["total"],1.)
        self.assertLessEqual(d["outer"]["radius"],c.w.read("annulus")["radius"])
        with self.assertRaises(ValueError):
            c.assemble(d["rows"][:-1],d["corners"],d["transfer"])
