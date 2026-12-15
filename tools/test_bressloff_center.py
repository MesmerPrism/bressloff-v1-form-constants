import unittest
import json

import bressloff_center as c
import numpy as np


class CenterTests(unittest.TestCase):
    def test_rings_and_bars(self):
        x,y=np.indices((192,192))-95.5
        rings=np.cos(np.hypot(x,y)*.6)
        bars=np.cos(x*.6)
        a=c.score(rings)
        self.assertGreater(a["center"],.99)
        self.assertGreater(a["advantage"],.10)
        self.assertLess(c.score(bars)["advantage"],.01)
        self.assertAlmostEqual(a["advantage"],c.score(1.-rings)["advantage"])
        self.assertAlmostEqual(a["advantage"],c.score(np.rot90(rings))["advantage"])

    def test_flat_and_invalid(self):
        a=c.score(np.ones((192,192)))
        self.assertEqual(a["advantage"],0.)
        self.assertTrue(a["flat"])
        for u in (np.ones((193,192)),np.full((192,192),np.nan)):
            with self.assertRaises(ValueError):
                c.score(u)

    def test_scrambled_power(self):
        u=np.random.default_rng(42).standard_normal((192,192))
        y=c.scramble(u,1)
        np.testing.assert_allclose(abs(np.fft.fft2(y)),abs(np.fft.fft2(u)),atol=1.e-10)
        self.assertFalse(np.allclose(y,u))

    def test_decision_requires_both_controls_and_both_methods(self):
        self.assertFalse(c.agrees(-.01,[[.1,.2]]*4))
        self.assertFalse(c.agrees(.1,[[.1,.2]]*3+[[0.,.1]]))
        self.assertTrue(c.agrees(.1,[[.01,.2]]*4))

    def test_participant_weighting(self):
        people = {}
        for i in [0,1,2]:
            people[i] = {f:[dict.fromkeys((*c.NAMES,"adjusted","center","displaced"),float(i)+f/100)
                             | {"flat":i==2 and f==11} for _ in range(1 if f==80 else 3)]
                         for f in c.FREQUENCIES}
        p = c.summarize(people)["pooled"]
        self.assertAlmostEqual(p["primary"]["mean"],1.255)
        self.assertAlmostEqual(p["nonflat"]["mean"],.755)
        people[0][40].pop()
        with self.assertRaises(ValueError):
            c.summarize(people)

    def test_locked_prediction(self):
        d = json.loads((c.ROOT/"reports/bressloff-center.json").read_bytes())
        prior = c.forward()
        self.assertEqual(d["model"]["protocol_sha256"],prior["protocol_sha256"])
        for r,obs in zip(prior["panels"],d["model"]["panels"],strict=True):
            self.assertEqual(r["panel"],obs["panel"])
            for k in c.NAMES:
                self.assertAlmostEqual(r[k],obs[k],places=10)
        bounds = []
        for key,n in [("drawings",55),("interface",54)]:
            s = d["studies"][key]
            self.assertEqual(s["participants"],n)
            p = s["pooled"]
            for k in ("adjusted","primary"):
                bounds.append(p[k]["ci95"])
                self.assertEqual(p[k]["n"],n)
                self.assertAlmostEqual(p[k]["mean"],np.mean([f[k]["mean"] for f in s["conditions"] if f["hz"]!=80]))
            self.assertAlmostEqual(p["adjusted"]["mean"],p["primary"]["mean"]-p["random"]["mean"])
        self.assertEqual(d["directional_agreement"],c.agrees(prior["means"]["primary"],bounds))

    def test_interval(self):
        v=c.interval([.1,.2,.3,.4])
        self.assertEqual(v["n"],4)
        self.assertAlmostEqual(v["mean"],.25)
        self.assertLess(v["ci95"][0],.25)
        self.assertGreater(v["ci95"][1],.25)
