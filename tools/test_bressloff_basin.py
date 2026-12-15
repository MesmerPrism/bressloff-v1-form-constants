import unittest
import json
from pathlib import Path

import bressloff_basin as b
import numpy as np


class BasinTests(unittest.TestCase):
    def test_matched_reference_and_complete_grid(self):
        def read(name):
            return json.loads((Path(__file__).resolve().parents[1]/"reports"/f"bressloff-{name}.json").read_bytes())
        trials = read("basin")["trials"]
        rows = {(t["kind"],t["period_factor"],t["m"],t["shift"]):t for t in trials}
        self.assertEqual(list(rows),b.CASES)
        for (_,_,m,shift),row in rows.items():
            self.assertEqual([r["seed"] for r in row["runs"]],list(b.SEEDS[:2] if m==48 or shift else b.SEEDS))
            for run in row["runs"]:
                self.assertEqual([x["time"] for x in run["trace"]],[1800,3000,6000])
                for x in run["trace"]:
                    self.assertLessEqual(x["top_two"],1+1e-12)
                    self.assertAlmostEqual(x["top_two"],sum(y["share"] for y in x["peaks"][:2]))
        for t in read("relaxation")["trials"]:
            c=t["domain"]
            if c["angle"]!=120 or c["kind"]=="bulk":
                continue
            ref=rows[c["kind"],1.,24,0.]
            for older in t["runs"]:
                current=next(r for r in ref["runs"] if r["seed"]==older["seed"])
                for a,d in zip(older["trace"][:3],current["trace"],strict=True):
                    self.assertEqual(a["peak"]["mode"],d["peaks"][0]["mode"])
                    self.assertAlmostEqual(a["peak"]["share"],d["peaks"][0]["share"],places=9)

    def test_strip_and_competing_waves(self):
        c=b.domain("odd",.95,24)
        x,y=np.indices((27,27))[...,None]*2*np.pi/27
        field=np.cos(3*x+3*y)*np.ones(24)
        single=b.measure(c,field,0)
        self.assertAlmostEqual(single["top_two"],1)
        self.assertEqual(single["family"],"single")
        pair=b.measure(c,field+.9*np.cos(3*x+y),0)
        self.assertEqual(pair["family"],"oblique")
        self.assertAlmostEqual(pair["angle"],40.89339465,places=6)
        mixed=b.measure(c,field+np.cos(3*x)+np.cos(3*y),0)
        self.assertEqual(mixed["family"],"mixed")

    def test_shifted_identification(self):
        c=b.domain("even",1.,24)
        plain=b.kernel(c,0.)
        shifted=b.kernel(c,1/3)
        np.testing.assert_array_equal(plain[1],b.em.build(c)[1])
        np.testing.assert_array_equal(shifted[1][:,0],plain[1][:,0])
        np.testing.assert_allclose(shifted[1][1,3],plain[1][0,3])
        self.assertGreater(np.linalg.norm(shifted[1]-plain[1]),.01)

    def test_angular_samples_and_gain(self):
        lo,hi=[b.domain("odd",1.,m) for m in (24,48)]
        self.assertEqual(lo["critical_mu"],hi["critical_mu"])
        self.assertEqual(lo["critical_q"],hi["critical_q"])
        u,v=[b.em.initial(c,[11]) for c in (lo,hi)]
        np.testing.assert_allclose(u,v[...,::2],atol=1.e-16)
