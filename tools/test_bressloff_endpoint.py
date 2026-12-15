import json
import unittest

import bressloff_endpoint as ep
import numpy as np


class EndpointTest(unittest.TestCase):
    def test_equal_gain_export(self):
        from bressloff_endpoint_plot import records
        fields=[dict(n=n,ratio=1/n,x=2/n,mode_rms=3/n) for n in (45,63,81)]
        row=dict(excess=.08,fields=fields,differences=[
            dict(previous_n=45,n=63,field=.001,wave=.002,projection=.005,within=True),
            dict(previous_n=63,n=81,field=.01,wave=.02,projection=.05,within=False)])
        data=dict(arms=[dict(arm="small",rows=[row])])
        a,b=list(records(data))
        self.assertAlmostEqual(a["projection_error_pct"],.5)
        self.assertEqual(b["excess_pct"],8.)
        self.assertEqual(b["from_sites"],63)
        self.assertAlmostEqual(b["to_ratio"],1/81)
        self.assertEqual(b["wave_error_pct"],2.)

    def test_equal_gain_only(self):
        a = np.ones((9,9,24))
        with self.assertRaises(ValueError):
            ep.compare(a, a, {"excess":.06}, {"excess":.07})

    def test_projection_does_not_determine_wave_or_field(self):
        def create(n, amplitude, other):
            x,y = np.indices((n,n))[...,None]*2*np.pi/n
            phi = 2*np.pi*np.arange(24)/24
            return np.cos(x)*(np.cos(phi)+amplitude*np.sin(phi))+other*np.cos(y)
        r = {"excess":.06,"x":1.}
        a,b = create(9,0.,0.),create(15,1.,1.)
        delta = ep.compare(a,b,r,r)
        self.assertAlmostEqual(delta["projection"],0.)
        self.assertAlmostEqual(delta["wave"],np.sqrt(.5))
        self.assertAlmostEqual(delta["field"],np.sqrt(.75))
        self.assertAlmostEqual(delta["wave_energy_fraction"],1/3)
        self.assertFalse(delta["within"])
        same = ep.compare(a,create(15,0.,0.),r,r)
        self.assertLess(same["field"],1.e-14)
        self.assertTrue(same["within"])

    def test_schedule(self):
        self.assertEqual(len(ep.GAINS),17)
        self.assertEqual((ep.GAINS[0],ep.GAINS[-1]),(.06,.1))
        np.testing.assert_allclose(np.diff(ep.GAINS),.0025)
        self.assertTrue(set(ep.CONTROLS).issubset(ep.GAINS))

    def test_first_failure_is_not_relabelled(self):
        rows = [dict(excess=e,within=ok) for e,ok in zip([.06,.07,.08],[True,False,True])]
        self.assertEqual(ep.prefix(rows),dict(last=.06,first_miss=.07))
        self.assertEqual(ep.prefix(rows[:1]),dict(last=.06,first_miss=None))
        self.assertEqual(ep.prefix(rows[1:]),dict(last=None,first_miss=.07))

    def test_archived_data(self):
        d = json.loads((ep.b.ROOT/"reports/bressloff-endpoint.json").read_bytes())
        self.assertFalse(d["calibration_claim_allowed"])
        self.assertEqual([r["arm"] for r in d["arms"]],["small","large"])
        for arm in d["arms"]:
            self.assertEqual(len(arm["rows"]),17)
            self.assertEqual(len(arm["restarts"]),3)
            for row in arm["rows"]:
                self.assertEqual([f["n"] for f in row["fields"]],[45,63,81])
                self.assertEqual(len(row["differences"]),2)
                for f in row["fields"]:
                    self.assertLess(f["residual"],5.e-13)
                    self.assertGreaterEqual(f["mode_rms"]+1.e-12,abs(f["x"]))
                for delta in row["differences"]:
                    self.assertEqual(delta["within"],all(delta[k]<=t for k,t in ep.LIMITS.items()))
                    self.assertLessEqual(delta["wave_energy_fraction"],1.+1.e-10)
            for check in arm["restarts"]:
                self.assertEqual(len(check["grids"]),3)
                self.assertEqual(max(r["field"] for r in check["grids"]),check["relative_l2"])
                for r in check["grids"]:
                    if arm["arm"]=="small" and r["n"]==81 and check["excess"]==.10:
                        # The two fixed points are distinct even at identical gain and grid.
                        self.assertGreater(r["field"],.009)
                        self.assertGreater(r["wave"],.35)
                    else:
                        self.assertLess(r["field"],1.e-7)
                        self.assertLess(r["wave"],1.e-7)
            reference=json.loads((ep.b.ROOT/"reports/bressloff-beyond.json").read_bytes())
            error=[]
            for item in reference["checks"]:
                if item["arm"]!=arm["arm"]:
                    continue
                row=next(r for r in arm["rows"] if r["excess"]==item["excess"])
                field=next(f for f in row["fields"] if f["n"]==item["n"])
                error.append(abs(field["ratio"]-item["ratio"]))
            self.assertAlmostEqual(max(error),arm["archive_max_abs"],places=9)

    def test_refined_path_schedule(self):
        import bressloff_paths as p
        self.assertEqual(p.FORWARD[::2],ep.GAINS[8:])
        self.assertEqual(p.REVERSE,p.FORWARD[-1:-6:-1])
        self.assertAlmostEqual(p.FORWARD[1]-p.FORWARD[0],.00125)

    def test_refined_path_report(self):
        data=json.loads((ep.b.ROOT/"reports/bressloff-paths.json").read_bytes())
        self.assertEqual(len(data["controls"]),9)
        for r in data["controls"]:
            self.assertLess(r["difference"]["field"],1.e-9)
            self.assertLess(r["difference"]["wave"],1.e-8)
            self.assertLess(r["from_six_ratio_change"],1.e-9)
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(data["paths"][-1]["excess"],.1)
        self.assertGreater(data["paths"][-1]["translation_lower_bound"],.008)
        earlier=json.loads((ep.b.ROOT/"reports/bressloff-endpoint.json").read_bytes())
        check=earlier["arms"][0]["restarts"][-1]["grids"][-1]
        for metric in ("field","wave"):
            self.assertAlmostEqual(check[metric],data["paths"][-1]["difference"][metric],places=9)
        for row in data["controls"]+data["paths"]:
            self.assertLessEqual(row["translation_lower_bound"],row["difference"]["field"]+1.e-12)
            for key in ("first","second"):
                self.assertEqual(row["excess"],row[key]["excess"])
                self.assertLess(row[key]["residual"],5.e-13)
        self.assertTrue(len(data["paths"])==5 or data["reverse_stop"] is not None)
