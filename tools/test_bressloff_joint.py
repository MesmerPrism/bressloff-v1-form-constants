import copy
import unittest

import numpy as np
import bressloff_joint as j


class JointTests(unittest.TestCase):
    def test_continuous_aperture_tail(self):
        bounds=j.high_modes()
        self.assertLess(bounds["upper"],-.0004)
        self.assertLess(bounds["outside_207"],-.0026)
        self.assertLess(bounds["outside_225"],-.0028)
        self.assertLess(bounds["dimension"],12100)
        for r in [40,60,90,120]:
            for theta in [0,.5,1.3,1.57]:
                self.assertLess(j.c.aperture_test(1024,theta,r),j.tail_multiplier(r))
        with self.assertRaises(ValueError):
            j.tail_multiplier(8)

    def test_archive(self):
        data=j.w.read("joint")
        rows=data["rows"]
        replay=j.assemble(rows,data["spatial_field"])
        self.assertEqual(replay,data)
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual([r["field"]["schedule"]["nodes"] for r in rows],[1930,2101])
        self.assertEqual(data["native_spatial_rate"]["classification"],"above")
        self.assertTrue(data["spatial_field"]["within"])
        for path,value in [(("field","source_sha256"),"bad"),(("rate","sha256"),"mismatch"),
                           (("rate","shift"),[.1,0]),(("rate","aperture_nodes"),96),
                           (("field","independent_residual"),.0001),(("rate","verification_order"),1930),
                           (("rate","q"),1.),(("field","mu"),.5)]:
            broken=copy.deepcopy(rows)
            broken[0][path[0]][path[1]]=value
            with self.assertRaises(ValueError):
                j.assemble(broken,data["spatial_field"])
        with self.assertRaises(ValueError):
            j.assemble(rows[:1],data["spatial_field"])

    def test_comparison(self):
        x=dict(rate=-1.,slopes=dict(minimum=.5,maximum=1.),eigen_residual=.0002)
        y=dict(x,rate=-1.001)
        row=j.compare_rates(x,y)
        self.assertTrue(row["within"])
        self.assertEqual(row["classification"],"unresolved")
        self.assertEqual(j.compare_rates(x,x)["classification"],"below")
        self.assertEqual(j.compare_rates(x,dict(x,rate=-1.1))["classification"],"above")

    def test_wide_rule_probe(self):
        h=j.bw.b.Hexagon("even",11,48)
        ix=np.arange(-5,6)
        shift=(.0033,.004)
        y=np.random.default_rng(42).standard_normal(h.mode.shape)
        direct=j.c.shifted_diagonal(h,ix,shift,621)
        ref=y@h.local+y*direct
        out=j.sp._filter(h,ix+shift[0],ix+shift[1],y,621)
        np.testing.assert_allclose(out,ref,rtol=0.,atol=2.e-15)

    def test_shifted_band_bound_and_quadrature(self):
        h=j.bw.b.Hexagon("even",11,48)
        ix=np.arange(-5,6)
        shift=(.47,-.48)
        np.testing.assert_allclose(j.shifted_symbol(h,ix,shift,207),
               j.c.shifted_diagonal(h,ix,shift,207),rtol=0.,atol=2.e-15)
        for n in j.GRIDS:
            for x,y in [(0.,0.),(.5,-.5),(-.49,.18),j.sr.baseline()["shift"]]:
                a,b=(j.s.indices(n,d)+d for d in (x,y))
                q=h.c["critical_q"]
                norm=q*np.max(np.sqrt(a[:,None]**2-a[:,None]*b+b**2))
                self.assertLessEqual(norm,j.c.schedule(q,n)["max_wave_number"]+1.e-12)
        d=np.array([0.,.1,1.,2.,49.,50.,80.,144.,304.,997.])
        np.testing.assert_allclose(j.gaussian_pair(d),np.exp(-d)-np.exp(-9*d),rtol=1.e-15,atol=2.e-22)

    def test_refined_probe(self):
        h=j.bw.control_cell(11,48,13)
        a=j.s.op.Padded(h,33)
        v=j.bw.b.even(np.random.default_rng(42).standard_normal(h.mode.shape))
        f=j.s.Field(a,.2*v)
        blk=j.s.Sector(f,(.003,-.002))
        blk.diag=j.c.shifted_diagonal(h,blk.ix,blk.shift,13)
        ref=blk.action(v)-v
        args=(a,f.u,blk.shift,blk.ix,blk.iy,v)
        self.assertGreater(np.linalg.norm(j.sp.action(*args)-ref),.001)
        np.testing.assert_allclose(j.sp.action(*args,order=13),ref,atol=2.e-10)

    def test_signed_multiplier(self):
        # The real FFT stores a half-plane. Conjugacy reverses both axes.
        h=j.bw.control_cell(11,48,13)
        ix=np.arange(-5,6)
        np.testing.assert_allclose(j.full_symbol(h),
            j.c.shifted_diagonal(h,ix,(0.,0.),13),atol=2.e-15)
        self.assertGreater(abs(j.full_symbol(h)-j.c.shifted_diagonal(h,ix,(0.,0.),96)).max(),1.e-5)

    def test_corrector(self):
        h=j.bw.control_cell(11,48,17)
        a=j.s.op.Padded(h,33,-.1)
        v=np.random.default_rng(42).standard_normal(h.mode.shape)
        v=j.bw.b.even(v)*1.e-3
        u,hist,it=j.c.correct(a,v,diagonal=j.full_symbol(h))
        self.assertLess(abs(u).max(),1.e-10)
        self.assertLess(hist[-1],1.e-13)
        self.assertEqual(len(hist),len(it)+1)
        with self.assertRaises(ValueError):
            j.c.correct(a,v,diagonal=h.diag)
