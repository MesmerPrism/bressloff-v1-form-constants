import math
import unittest

import bressloff_cross_budget as b


def point(n, m, rate=-1., radius=.001):
    return dict(n=n, m=m, rate=rate, residual=radius/2., radius=radius)


class CrossBudgetTests(unittest.TestCase):
    def setUp(self):
        self.rows = [point(243,96),point(279,96,-1.1),
                     point(243,120,-1.2),point(279,120,-1.3)]

    def test_additive_increments_cancel(self):
        result = b.interaction(*self.rows)
        self.assertAlmostEqual(result["signed"],0.)
        self.assertTrue(result["includes_zero"])
        self.assertAlmostEqual(result["interval"][0],-.004)
        self.assertAlmostEqual(result["relative_abs_interval"][1],.004/1.299)

    def test_nonzero_interaction(self):
        self.rows[-1]["rate"] = -1.31
        result = b.interaction(*self.rows)
        self.assertAlmostEqual(result["signed"],-.01)
        self.assertFalse(result["includes_zero"])
        self.assertAlmostEqual(result["relative_abs_interval"][0],.006/1.311)

    def test_reject_swapped_or_incomplete_corners(self):
        a,b0,c,d = self.rows
        for rows in [(a,c,b0,d),(a,b0,c,c),(a,b0,c,point(279,144))]:
            with self.assertRaises(ValueError):
                b.interaction(*rows)

    def test_invalid_rate_error(self):
        a,b0,c,d = self.rows
        for v in (point(279,120,0.),point(279,120,math.nan),point(279,120,-.001),
                  point(279,120,radius=-.01)):
            with self.assertRaises(ValueError):
                b.interaction(a,b0,c,v)

    def test_reject_altered_certificates(self):
        record = dict(point(279,96), field_sha256="1"*64, vector_sha256="2"*64, vector="v")
        transfer = dict(n=279, m=96, aperture_nodes=2617, original_metric_residual=.0005,
                        transferred_radius=.001)
        row = dict(record, field="f", transfer=transfer)
        b.verify(record,"f",row)
        for key,val in (("rate",1.),("residual",.0001),("radius",.002),
                        ("field","g"),("vector_sha256","3"*64),("transfer",dict(transfer,aperture_nodes=2273))):
            with self.assertRaises(ValueError):
                b.verify(record,"f",dict(row,**{key:val}))


if __name__=="__main__":
    unittest.main()
