import unittest

import numpy as np
import bressloff_filter as f


class FilterTests(unittest.TestCase):
    def test_outlier(self):
        # Exclude two neutral vectors and amplify a third, hidden positive mode.
        vals=np.array([0.,0.,-.5,.0001])
        q=np.eye(4)[:2]
        def run():
            return f.recurrence(lambda x:vals*x,q,q,np.ones(4),240)
        y=run()
        self.assertAlmostEqual(np.linalg.norm(y[:2]),0.)
        x=(2*vals-f.LOWER-f.UPPER)/(f.UPPER-f.LOWER)
        self.assertAlmostEqual(y[3]/np.cosh(240*np.arccosh(x[3])),1.,places=8)
        self.assertGreater(y[3],1.e6)
        self.assertLessEqual(abs(y[2]),1.)

    def test_defect_gain(self):
        x=1.00012
        t=np.arccosh(x)
        ratio=np.sum(np.sinh(np.arange(1,f.DEGREE+1)*t))/np.sinh(t)/np.cosh(f.DEGREE*t)
        self.assertLess(ratio,1/(x-1))

    def test_archive(self):
        d=f.g.w.read("filter")
        replay=f.analyze(d["polynomial"],d["transfer"])
        for key in ["even_gap","root_gap","miss_with_defects","miss_exact"]:
            self.assertAlmostEqual(d[key]/replay[key],1.)
        self.assertLess(d["miss_with_defects"],.0001)
        self.assertGreater(d["even_gap"],.001)
        self.assertGreater(d["root_gap"],.00147)
        self.assertLess(d["root_gap"],d["even_gap"])
        self.assertLess(-f.THRESHOLD-d["root_gap"],d["area_transfer_budget"])
        self.assertLess(d["root_area"]["negative"],f.g.w.read("gaps")["coverage"][-1]["negative"])
        self.assertGreater(d["root_area"]["negative"],.8)
        with self.assertRaises(ValueError):
            f.analyze(dict(d["polynomial"],weighted_norm=1.e7),d["transfer"])
