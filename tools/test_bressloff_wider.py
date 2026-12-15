import unittest

import numpy as np
import bressloff_wider as b


class WiderTest(unittest.TestCase):
    def test_comparisons_and_provenance(self):
        data=b.w.read("wider")
        changes={(r["coarse"],r["fine"]):r["field"] for r in data["comparisons"]}
        self.assertEqual(b.assemble(data["rows"],changes),data)
        self.assertEqual({y-x for x,y in changes},{18,36})
        with self.assertRaises(ValueError):
            b.assemble(data["rows"][:-1],changes)
        row=data["rows"][0]
        for key in ("mu","verification_order","shift","sha256"):
            with self.subTest(key=key),self.assertRaises(ValueError):
                b.assemble([dict(row,rate=dict(row["rate"],**{key:None})),*data["rows"][1:]],changes)
        changes[225,243]=dict(changes[225,243],field=1.)
        with self.assertRaises(ValueError):
            b.assemble(data["rows"],changes)

    def test_quadrature(self):
        h=b.s.b.Hexagon("even",11,48)
        ix=np.array([-132,-70,-16,-7,0,3,14,30,125,133,146])
        for shift in [(0.,0.),(.008,.002),(.5,-.5)]:
            for n in (95,384):
                x=b.symbol(h,ix,ix,shift,n)
                ref=b.c.shifted_diagonal(h,ix,shift,n)
                np.testing.assert_allclose(x,ref,rtol=0.,atol=2.e-15)

    def test_reconstruction(self):
        h=b.s.b.Hexagon("even",11,48)
        idx=np.arange(-5,6)
        np.testing.assert_allclose(b.symbol(h,idx,idx,(0.,0.),96),b.j.full_symbol(h),atol=2.e-15)
