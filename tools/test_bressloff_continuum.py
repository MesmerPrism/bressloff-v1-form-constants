import copy
import unittest

import numpy as np
from scipy.fft import fftshift, fft2, ifftshift, ifft2

import bressloff_continuum as study


class ContinuumTests(unittest.TestCase):
    def test_slope_cg(self):
        h=study.bw.b.Hexagon("even",11,24)
        a=study.bw.op.Padded(h,33,-.1)
        rng=np.random.default_rng(42)
        u=study.bw.b.even(rng.normal(size=h.mode.shape))
        f,_=study.field_block(a,u)
        blk=study.s.Sector(f,(0.,0.))
        x=study.bw.b.even(rng.normal(size=h.mode.shape))
        slope=study.bw.b.response(a.lift(u),h.bias)[1]
        rhs=-a.derivative(x,slope)
        d=fftshift(fft2(rhs,axes=(0,1),norm="forward"),axes=(0,1))
        v,err,_=study.w.solve(blk,d.real)
        y=ifft2(ifftshift(v,axes=(0,1)),axes=(0,1),norm="forward").real
        self.assertLess(err,1.e-10)
        self.assertLess(study.bw.b.relative(y,x),1.e-9)

    def test_extrapolation(self):
        lo,hi,test=135,171,207
        def value(n):
            return -1.-10./n**2
        pred=study.extrapolate(lo,hi,value(lo),value(hi),2,test)
        self.assertAlmostEqual(pred,value(test))
        self.assertAlmostEqual(study.extrapolate(lo,hi,value(lo),value(hi),2),-1.)
        with self.assertRaises(ValueError):
            study.extrapolate(lo,lo,1.,2.,3)

    def test_archive(self):
        d=study.w.read("continuum")
        self.assertFalse(d["calibration_claim_allowed"])
        self.assertEqual(len(d["new"]),len(study.NEW))
        self.assertTrue(all(r["rate"]["sign"]=="negative" for r in d["new"]))
        self.assertTrue(all(r["field"]["independent_residual"]<5.e-12 for r in d["new"]))
        def replay_rows(new,control,defect=d["aperture_defect"]):
            return study.assemble(new,control,defect)
        replay=replay_rows(d["new"],d["control"])
        for key in ("comparisons","control_change","predictions"):
            self.assertEqual(d[key],replay[key])
        with self.assertRaises(ValueError):
            replay_rows(d["new"][:-1],d["control"])
        for key in ("degrees","n","p","m","sha256"):
            rows=copy.deepcopy(d["new"])
            rows[0]["rate"][key]=0
            with self.assertRaises(ValueError):
                replay_rows(rows,d["control"])
        with self.assertRaises(ValueError):
            replay_rows(d["new"],dict(d["control"],aperture_nodes=96))
        with self.assertRaises(ValueError):
            replay_rows(d["new"],dict(d["control"],diagonal_change=1.))
        with self.assertRaises(ValueError):
            replay_rows(d["new"],dict(d["control"],rate_error=1.))
        with self.assertRaises(ValueError):
            replay_rows(d["new"],d["control"],dict(d["aperture_defect"],sha256="wrong field"))

    def test_defect(self):
        h=study.bw.b.Hexagon("even",11,24)
        u=study.bw.b.even(np.random.default_rng(42).standard_normal(h.mode.shape))
        r=study.defect(u,h,8)
        self.assertGreater(abs(r["corrected_rms"]-r["original_rms"]),1.e-6)
        self.assertLess(r["closure_max"],1.e-13)

    def test_control(self):
        h=study.bw.b.Hexagon("even",11,24)
        a=study.bw.op.Padded(h,33,-.1)
        u=study.bw.b.even(np.random.default_rng(42).standard_normal(h.mode.shape))
        f,_=study.field_block(a,u)
        blk=study.s.Sector(f,(.12,-.07))
        diag=study.shifted_diagonal(h,blk.ix,blk.shift,96)
        np.testing.assert_allclose(blk.diag,diag,atol=1.e-12)
        rate,err,v=blk.leading()
        r=study.control_probe(a,u,blk,v,rate,128)
        self.assertLess(err,1.e-9)
        self.assertLess(r["finite_difference_residual"],1.e-9)
        self.assertLess(r["rate_error"],1.e-10)

    def test_aperture(self):
        q=study.w.read("spatial-rates")["q"]
        a=study.aperture(q)
        for r in a["modes"][:4]:
            lo,hi=r["exact_range"]
            self.assertTrue(lo<r["orders"][-1]<hi)
            self.assertGreater(r["absolute_lower"],4.9e-4)
        self.assertGreater(a["operator_limsup_lower"],.0019)

    def test_schedule(self):
        q=study.w.read("spatial-rates")["q"]
        r=study.schedule(q,207)
        self.assertLessEqual(r["bound"],r["tolerance"])
        self.assertGreater(r["nodes"],study.schedule(q,171)["nodes"])
        for mode in study.aperture(q)["modes"][:4]:
            i,j=mode["i"],mode["j"]
            value=study.aperture_test(r["nodes"],np.arctan2(np.sqrt(.75)*j,i-.5*j),mode["wave_number"])
            lo,hi=mode["exact_range"]
            self.assertTrue(lo<value<hi)

    def test_widths(self):
        d=study.w.read("continuum")
        pairs={(r["coarse"],r["fine"]) for r in d["comparisons"]}
        self.assertEqual(pairs,{(n-j,n) for n in study.NEW for j in (18,36)})
        for r in d["comparisons"]:
            self.assertLessEqual(r["interval"][0],r["rate_change"])
            self.assertGreaterEqual(r["interval"][1],r["rate_change"])
        self.assertEqual(d["predictions"][0]["training"],[135,171])
        self.assertEqual(d["predictions"][-1]["training"],[study.NEW[-1]-36,study.NEW[-1]])
        for p in d["predictions"][:3]:
            self.assertEqual([r["n"] for r in p["heldout"]],list(study.NEW))
            for r in p["heldout"]:
                self.assertLessEqual(r["interval"][0],r["change"])
                self.assertGreaterEqual(r["interval"][1],r["change"])
        self.assertLess(d["control_change"]["interval"][1],d["rate_benchmark"])
        self.assertGreater(d["control_change"]["interval"][0],0)

    def test_plot_values(self):
        x,y=study.chart_data(study.w.read("continuum"))
        self.assertEqual(sorted(x),[18,36])
        self.assertEqual([r[0] for r in x[18]],list(range(117,226,18)))
        self.assertEqual([r[0] for r in x[36]],list(range(135,226,18)))
        self.assertEqual([r[0] for r in y],[171,*study.NEW])
        for n,native,reference,lower,upper in y:
            self.assertTrue(lower<reference<upper<native)
