import json
import unittest

import numpy as np
import bressloff_connection as c


class ConnectionTests(unittest.TestCase):
    def setUp(self):
        self.d=json.loads((c.b.ROOT/"reports/bressloff-connection.json").read_bytes())

    def assemble(self):
        return c.assemble(*(self.d[key] for key in ["high","low","junction","splice","roll","refined","turn"]))

    def test_refined_gain(self):
        self.d["refined"][0]["field"]["excess"]+=1.e-8
        with self.assertRaises(ValueError):
            self.assemble()

    def test_archived_metrics(self):
        self.assertEqual(self.d,self.assemble())
        self.assertFalse(self.d["calibration_claim_allowed"])
        self.assertLess(self.d["max_match_45"],2.e-10)
        self.assertLess(self.d["high"][5]["match_99"],1.e-10)
        self.assertLess(self.d["max_independent"],5.e-12)
        self.assertLess(self.d["junction"]["fold"]["excess"],self.d["junction"]["exchange"])

    def test_missing_overlap(self):
        self.d["high"].pop(5)
        with self.assertRaises(ValueError):
            self.assemble()

    def test_wrong_phase(self):
        self.d["high"][5]["reverse_99"]["yz_sign"]=1
        with self.assertRaises(ValueError):
            self.assemble()

    def test_wrong_roll_sign(self):
        self.d["roll"]["rows"][2]["x"]*=-1
        with self.assertRaises(ValueError):
            self.assemble()

    def test_unresolved_crossing(self):
        self.d["junction"]["bracket"][0]["mode"]["difference_share"]=.1
        with self.assertRaises(ValueError):
            self.assemble()

    def test_wrong_rate_sign(self):
        self.d["junction"]["fold"]["right"]["rate"]*=-1
        with self.assertRaises(ValueError):
            self.assemble()

    def test_shift_and_gain(self):
        x=np.arange(11)*2*np.pi/11
        u=np.cos(x[:,None,None])+np.cos(x[None,:,None])+np.cos(x[:,None,None]+x[None,:,None])
        v=np.cos(x[:,None,None])-np.cos(x[None,:,None])-np.cos(x[:,None,None]+x[None,:,None])
        p,q=dict(yz_sign=1,excess=.06),dict(yz_sign=-1,excess=.06)
        self.assertLess(c.difference(u,p,v,q),2.e-14)
        q["excess"]+=1.e-8
        with self.assertRaises(ValueError):
            c.difference(u,p,v,q)

    def test_jacobian(self):
        h=c.b.Hexagon("even",11,24)
        calc=c.Corrector(h)
        rng=np.random.default_rng(42)
        u=c.b.even(rng.normal(size=h.mode.shape)*.1)
        v=c.b.even(rng.normal(size=u.shape))
        s=c.pad.Padded(h,33,.01)
        j=calc.linearize(s,u)
        expected=(s.rhs(u+1.e-5*v)-s.rhs(u-1.e-5*v))/2.e-5
        observed=calc.values(j(calc.coeff(v)))
        self.assertLess(c.b.relative(observed,expected),2.e-9)
