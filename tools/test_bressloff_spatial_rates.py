import math
import unittest

import numpy as np
import bressloff_spatial_rates as study


class SpatialRateTests(unittest.TestCase):
    def setUp(self):
        self.slopes=[dict(n=n,p=p,minimum=.5,maximum=1.) for n,p in study.SPATIAL+[study.CONTROL]]

    def test_slope_distance(self):
        # A product KS with K symmetric and S positive need not be symmetric.
        slope=np.diag([.25,1.])
        a=np.array([[.4,.7],[.7,1.]])@slope-np.eye(2)
        eig=np.linalg.eigvals(a)
        v=np.array([.6,.8])
        rate=-.2
        err=np.linalg.norm(a@v-rate*v)
        distance=study.radius(err,.25,1.)
        self.assertAlmostEqual(distance,2*err)
        self.assertLessEqual(min(abs(eig-rate)),distance)
        with self.assertRaises(ValueError):
            study.radius(err,0.,1.)

    def test_rate_interval(self):
        low,high=study.interval(-1.3,-1.,.04,.02)
        for x in (-1.34,-1.26):
            for y in (-1.02,-.98):
                self.assertLessEqual(low,abs(x-y)/abs(y)+1.e-14)
                self.assertGreaterEqual(high,abs(x-y)/abs(y)-1.e-14)
        self.assertIsNone(study.interval(-1.,0.,.04,.02)[1])

    def test_fixed_direction(self):
        r=study.baseline()
        a,b=r["shift"]
        self.assertAlmostEqual(math.hypot(a-b/2,b*math.sqrt(.75)),1/128)
        self.assertAlmostEqual(math.degrees(math.atan2(b*math.sqrt(.75),a-b/2)),r["degrees"])
        other=study.w.read("longwave")["models"][1]["peak"]
        self.assertGreater(abs(other["degrees"]-r["degrees"]),.001)

    def test_change_uses_finer_denominator(self):
        a,b=dict(rate=-1.1),dict(rate=-1.)
        self.assertAlmostEqual(study.change(a,b),.1)
        self.assertAlmostEqual(study.change(b,a),1/11)
        self.assertIsNone(study.change(a,dict(rate=0.)))

    def test_phase_probe(self):
        s=study.s
        a=s.op.Padded(s.b.Hexagon("even",9,24),27)
        u=s.b.even(np.random.default_rng(42).standard_normal(a.h.mode.shape))*.25
        row=study.measure(s.Field(a,u))
        self.assertEqual(row["shift"],study.baseline()["shift"])
        self.assertEqual((row["n"],row["p"],row["m"]),(9,27,24))
        self.assertLess(row["finite_difference_residual"],1.e-9)
        self.assertLess(abs(row["observed_rate"]-row["rate"]),1.e-10)

    def test_measurement_integrity(self):
        sample=study.baseline()
        rows=[dict(sample,n=n,p=p) for n,p in study.JOBS]
        report=study.assemble(rows,self.slopes)
        self.assertEqual(len(report["rows"]),6)
        self.assertEqual(len(report["comparisons"]),8)
        self.assertEqual(report,study.assemble(list(reversed(rows)),self.slopes))
        with self.assertRaises(ValueError):
            study.assemble(rows,self.slopes[:-1])
        with self.assertRaises(ValueError):
            study.assemble(rows[:-1],self.slopes)
        with self.assertRaises(ValueError):
            study.assemble(rows+[rows[-1]],self.slopes)
        for error in ({"degrees":26.45},{"shift":[.009,.004]},{"sign":"positive"},
                      {"p":405},{"m":96},{"eigen_residual":.1},{"observed_rate":float("nan")}):
            with self.assertRaises(ValueError):
                study.assemble([dict(rows[0],**error)]+rows[1:],self.slopes)

    def test_evidence(self):
        data=study.w.read("spatial-rates")
        self.assertEqual(data,study.assemble(data["rows"][1:],data["slopes"]))
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(data["rows"][0],study.baseline())
        for row in data["rows"]:
            self.assertEqual(row["sign"],"negative")
            self.assertEqual(row["shift"],data["rows"][0]["shift"])
        records={(r["n"],r["p"]):r for r in data["rows"]}
        for c in data["comparisons"]:
            x,y=[records[tuple(c[key])]["rate"] for key in ("coarse","fine")]
            self.assertAlmostEqual(c["relative_change"],abs(x-y)/abs(y))
            self.assertEqual(c["within_rate_benchmark"],abs(x-y)/abs(y)<=.001)
            self.assertLessEqual(c["relative_interval"][0],c["relative_change"])
            self.assertGreaterEqual(c["relative_interval"][1],c["relative_change"])
