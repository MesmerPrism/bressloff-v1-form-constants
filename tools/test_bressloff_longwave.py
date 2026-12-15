import unittest

import numpy as np
import bressloff_longwave as w
import bressloff_sectors as s


class LongWaveTests(unittest.TestCase):
    def test_derivatives(self):
        h=s.b.Hexagon("even",11,24)
        a=s.op.Padded(h,33)
        u=s.b.even(np.random.default_rng(42).normal(size=h.mode.shape))
        f=s.Field(a,u)
        d=w.derivatives(h)
        dx,dy=.6,.8
        j=dy/np.sqrt(.75)
        step=1.e-4
        def k(t):
            return s.Sector(f,(t*(dx+j/2),t*j)).diag
        lo,c,hi=k(-step),k(0.),k(step)
        np.testing.assert_allclose((hi-lo)/(2*step),dx*d[0]+dy*d[1],atol=2.e-8)
        np.testing.assert_allclose((hi+lo-2*c)/(2*step**2),dx*dx*d[2]+dx*dy*d[3]+dy*dy*d[4],atol=1.e-8)

    def test_positive_metric_solve(self):
        h=s.b.Hexagon("even",11,24)
        a=s.op.Padded(h,33,-.1)
        u=s.b.even(np.random.default_rng(42).normal(size=h.mode.shape))
        blk=s.Sector(s.Field(a,u),(0.,0.))
        x=w.even(u)
        rhs=x-blk.action(x)
        v,err,n=w.solve(blk,rhs)
        self.assertLess(err,1.e-10)
        self.assertLess(s.b.relative(v,x),1.e-9)

    def test_continuous_enclosure(self):
        pencil=np.array([[[-1,.1],[.1,-3]],[[.3,.1],[.1,.4]],[[-2,.1],[.1,-1.5]]])
        row=w.envelope(pencil)
        values=w.rates(pencil,np.linspace(-90,90,10001))
        self.assertLessEqual(values.max(),row["upper_bound"])
        self.assertLess(row["upper_bound"],-.8)
        self.assertGreater(w.envelope(-pencil)["maximum"],0.)

    def test_fill(self):
        self.assertEqual(len(w.NEW),33)
        self.assertEqual(len(set(w.NEW)),33)
        self.assertFalse(set(w.NEW).intersection(s.CHECKS[99]))
        for d in (32,128):
            self.assertEqual(len([c for c in w.ALL if c[0]==d]),12)
        self.assertEqual(len(s.complete(8)),33)
        self.assertTrue(set(s.complete(8))<=set(w.ALL))

    def test_evidence(self):
        data=w.read("longwave")
        self.assertFalse(data["calibration_claim_allowed"])
        rebuilt=w.assemble(data["models"],data["new_cases"])
        self.assertEqual(data["coverage"],rebuilt["coverage"])
        self.assertEqual(data["new_cases"],rebuilt["new_cases"])
        self.assertEqual(len(data["comparisons"]),48)
        for a,b in zip(data["comparisons"],rebuilt["comparisons"],strict=True):
            for key in a:
                self.assertAlmostEqual(a[key],b[key],delta=1.e-11)
        for a,b in zip(data["models"],rebuilt["models"],strict=True):
            for key in a["envelope"]:
                self.assertAlmostEqual(a["envelope"][key],b["envelope"][key],
                                       delta=1.e-5 if key=="degrees" else 1.e-12)
        self.assertEqual(len(data["new_cases"]),66)
        for group in data["coverage"]:
            self.assertEqual(group["positive"]+group["unresolved"],0)
            self.assertEqual(group["tested"],33 if group["period"]==8 else 12)
        for model in data["models"]:
            self.assertLess(model["reciprocity_error"],1.e-9)
            self.assertLess(model["translation_residual"],1.e-8)
            self.assertLess(model["envelope"]["upper_bound"],0.)
        with self.assertRaises(ValueError):
            w.assemble(data["models"],data["new_cases"][1:])

    def test_fixed_angle(self):
        data=w.read("longwave")
        base=data["models"][0]
        self.assertEqual([r["m"] for r in base["orientation_checks"]],[72,96])
        for r in base["orientation_checks"]:
            self.assertEqual(r["shift"],base["peak"]["shift"])
            self.assertLess(abs(r["rate"]/base["peak"]["rate"]-1),.001)
        base["orientation_checks"][0]["shift"][0]+=.001
        with self.assertRaises(ValueError):
            w.assemble(data["models"],data["new_cases"])

    def test_longer_waves(self):
        data=w.read("longwave")
        base=data["models"][0]
        self.assertEqual([r["scale"] for r in base["longer"]],[256,1024])
        for r in base["longer"]:
            factor=128/r["scale"]
            np.testing.assert_allclose(r["shift"],np.array(base["peak"]["shift"])*factor)
            self.assertAlmostEqual(r["predicted"]/base["peak"]["predicted"],factor**2)
            self.assertEqual(r["sign"],"negative")
        base["longer"][0]["scale"]=128
        with self.assertRaises(ValueError):
            w.assemble(data["models"],data["new_cases"])

    def test_reflection(self):
        data=w.read("longwave")
        for model in data["models"]:
            r=model["reflected"]
            self.assertAlmostEqual(r["degrees"],-model["peak"]["degrees"])
            self.assertEqual(r["sign"],"negative")
            self.assertLess(r["relative_error"],.001)
        data["models"][0]["reflected"]=data["models"][0]["peak"]
        with self.assertRaises(ValueError):
            w.assemble(data["models"],data["new_cases"])

    def test_independent_mixed_term(self):
        # The two mixed derivative orderings must both contribute.
        for model in w.read("longwave")["models"]:
            rotated=np.array(model["pencil"])
            self.assertGreater(np.linalg.norm(rotated[1]),1.e-4)
            compare=[r for r in w.read("longwave")["comparisons"]
                     if r["n"]==model["n"] and r["d"]==128 and r["i"]==2 and r["j"]==1]
            self.assertEqual(len(compare),1)
            self.assertLess(compare[0]["relative_error"],.02)
