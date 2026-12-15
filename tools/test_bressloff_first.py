import unittest
import json
from pathlib import Path

import bressloff_first as first
import numpy as np
from bressloff_multicell import Rectangle, Sector
from bressloff_emergence import lateral


class FirstTests(unittest.TestCase):
    def test_complete_repetition_search(self):
        source=Path(__file__).resolve().parents[1]/"reports/bressloff-first.json"
        data=json.loads(source.read_bytes())
        self.assertEqual(len(data["fields"]),2)
        for field in data["fields"]:
            d=field["first"]
            self.assertLessEqual(d,field["limit"])
            self.assertTrue(all(not r["growing"] for r in field["sizes"][:d-2]))
            self.assertTrue(field["sizes"][d-2]["growing"])
            for i,r in enumerate(field["sizes"],2):
                self.assertEqual(r["cells"],i)
                self.assertEqual(sum(r["multiplicities"]),i*i-1)
            for r in field["probes"]:
                self.assertEqual(r["fine"]>0.,r["rate"]>0.)
                self.assertLess(r["residual"],1.e-10)
        self.assertFalse(data["calibration_claim_allowed"])

    def test_primitive_residue(self):
        self.assertEqual(first.primitive(10,2,6),(5,1,3))
        self.assertEqual(first.primitive(8,0,4),(2,0,1))
        self.assertEqual(first.primitive(6,3,2),(6,3,2))

    def test_direct_factorization(self):
        h=Rectangle(.50,13,24)
        self.assertTrue(first.full_positive(h,Sector(h,62,2,1)))
        self.assertFalse(first.full_positive(h,Sector(h,63,2,1)))

    def test_schur_endpoints(self):
        for ratio,last in ((.25,90),(.5,62)):
            h=Rectangle(ratio,13,24)
            a=first.Schur(h,9)
            self.assertTrue(a.positive(np.array([2,1])/48))
            self.assertFalse(a.positive(np.array([2,1])/(last+1)))
            self.assertTrue(a.positive(np.array([2,1])/(last-10)))

    def test_outer_bound(self):
        h=Rectangle(.25,13,24)
        self.assertGreater(first.outer_check(h)["minimum_gap"],first.GAP)
        self.assertGreater(first.outer_check(h,2.55)["minimum_gap"],.04)

    def test_batch_quadrature(self):
        points = np.random.default_rng(42).standard_normal((12,2))*3.
        expected = np.array([lateral("even",24,x,y) for x,y in points])
        np.testing.assert_allclose(first.diag(points,24),expected,atol=2e-15,rtol=0.)

    def test_sectors(self):
        rows = list(first.representatives(12))
        self.assertEqual(len(rows),len(set(rows)))
        for d in range(2,13):
            self.assertEqual(sum(m for size,_,_,m in rows if size==d),d*d-1)

    def test_lower_bound(self):
        h = Rectangle(.25,13,24)
        points = [(2,1,1),(3,1,0),(7,1,5),(48,2,1),(91,2,1)]
        shifts = np.array([[i/d,j/d] for d,i,j in points])
        lower = first.screen([h],shifts)[0]
        self.assertTrue(np.all(lower[:3]>0.))
        for val,(d,i,j) in zip(lower,points):
            rate,_,v = Sector(h,d,i,j).leading()
            self.assertLessEqual(val*h.root.min()**2 if val>0 else val*h.root.max()**2,-rate+2.e-12)
