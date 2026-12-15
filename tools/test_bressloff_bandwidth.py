import json
import unittest

import numpy as np
import bressloff_bandwidth as bw


class BandwidthTests(unittest.TestCase):
    def test_equal_gain_and_axis(self):
        u = np.random.default_rng(42).normal(size=(15,15,24))
        a = dict(n=15,m=24,p=45,mu=1.,field=dict(excess=.1,x=.05,native_y=-.2))
        d = bw.compare(u, a, bw.b.interpolate(u,(15,15,48)), dict(a,m=48))
        self.assertLess(d["field"],1.e-13)
        self.assertLess(d["wave"],1.e-13)
        self.assertTrue(d["within"])
        with self.assertRaises(ValueError):
            bw.compare(u,a,u,dict(a,mu=1.01))
        with self.assertRaises(ValueError):
            bw.compare(u,a,u,dict(a,field=dict(a["field"],native_y=.2)))
        with self.assertRaises(ValueError):
            bw.compare(u,a,u,dict(a,m=48))

    def test_endpoint_limits(self):
        u = np.random.default_rng(8).normal(size=(15,15,24))
        a = dict(n=15,m=24,p=45,mu=1.,field=dict(excess=.1,x=.05,native_y=-.2))
        for factor, passed in [(1.00099,True),(1.00101,False)]:
            v = bw.compare(factor*u,a,u,a)
            self.assertAlmostEqual(v["field"],factor-1)
            self.assertEqual(v["within"],passed)

    def test_control_preserves_normalization(self):
        h = bw.b.Hexagon("even",15,48)
        d = bw.aperture(h,96,h.c["critical_q"])
        np.testing.assert_allclose(d,h.diag,atol=2.e-15,rtol=0.)
        q = bw.control_cell(15,48,192)
        np.testing.assert_allclose(q.waves,h.waves,atol=1.e-13)
        np.testing.assert_allclose(q.diag[1,0],h.diag[1,0],atol=1.e-13)
        self.assertAlmostEqual(q.c["critical_q"],bw.control_cell(15,72,192).c["critical_q"])

    def test_archived_evidence(self):
        report=json.loads((bw.b.ROOT/"reports/bressloff-bandwidth.json").read_bytes())
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(report["limits"],dict(field=.001,wave=.01,projection=.01))
        self.assertEqual(len(report["rows"]),11)
        end=report["extension"]
        self.assertEqual((end["n"],end["m"],end["p"]),(171,48,513))
        self.assertEqual(end["source"],"n153-m48-p459")
        self.assertLess(end["field"]["residual"],5.e-12)
        self.assertLess(end["independent_residual"],5.e-12)
        self.assertLess(end["residual_684"],5.e-11)
        self.assertEqual(end["wide_source"],"n135-m48-p405")
        for d in (end["change"],end["wide_change"]):
            self.assertEqual(d["within"],all(d[k]<=t for k,t in report["limits"].items()))
        self.assertEqual(len(report["locked_angles"]),3)
        self.assertEqual(len(report["wider_steps"]),2)
        keyed={r["key"]:r for r in report["rows"]}
        self.assertFalse(keyed["cutoff-117"]["change"]["within"])
        self.assertTrue(keyed["n135-m48-p405"]["change"]["within"])
        self.assertLess(keyed["n135-m48-p540"]["change"]["field"],1.e-9)
        for r in report["locked_angles"]+report["wider_steps"]:
            lo,hi=(keyed[r[k]] for k in ("source","target"))
            self.assertEqual(lo["q"],hi["q"])
            self.assertEqual(lo["mu"],hi["mu"])
            self.assertEqual(lo["aperture_nodes"],hi["aperture_nodes"])
            if lo["m"]!=hi["m"]:
                self.assertEqual(lo["p"],hi["p"])
                self.assertEqual(lo["n"],hi["n"])
                self.assertEqual(lo["aperture_nodes"],768)
                self.assertLess(hi["residual_1024"],5.e-9)
            else:
                self.assertEqual(hi["n"]-lo["n"],36)
        for row in report["rows"]:
            self.assertLess(row["independent_residual"],5.e-12)
            self.assertLess(row["field"]["residual"],5.e-12)
            self.assertEqual(row["field"]["excess"],.1)
            if "change" in row:
                d=row["change"]
                self.assertEqual(d["within"],all(d[k]<=t for k,t in report["limits"].items()))
