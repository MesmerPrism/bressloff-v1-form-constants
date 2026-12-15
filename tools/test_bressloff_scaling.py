import copy
import unittest

import bressloff_scaling as study


class ScalingTests(unittest.TestCase):
    def test_scalar(self):
        roll=study.RefinedRoll("bulk",17,24,"finite")
        row=study.measure(roll,.005)
        self.assertLess(row["left_rate"]*row["right_rate"],0.)
        self.assertLess(row["paired_rate"],0.)
        self.assertEqual(row["branch"],"leading")
        self.assertAlmostEqual(row["ratio"],1.,delta=.05)
        with self.assertRaises(ValueError):
            study.measure(roll,0.)

    def test_scaling(self):
        folder=study.Path(__file__).resolve().parents[1]/"reports"
        data=study.json.loads((folder/"bressloff-scaling.json").read_bytes())
        rows=data["rows"]
        self.assertEqual(len(rows),30)
        self.assertEqual(data,study.assemble(rows))
        invalid=copy.deepcopy(rows)
        invalid[0]["dense_pairs"][0][1]=.1
        with self.assertRaises(ValueError):
            study.assemble(invalid)
        prior=study.json.loads((folder/"bressloff-exchange.json").read_bytes())
        for ref in prior["crossings"]:
            group=[r for r in rows if all(r[k]==ref[k] for k in ("kind","n","kernel","m"))]
            self.assertEqual(len(group),5)
            self.assertAlmostEqual(group[0]["excess"],ref["excess"],delta=2.e-12)
            self.assertTrue(all(a["ratio"]<b["ratio"] for a,b in zip(group,group[1:])))
            self.assertAlmostEqual(group[-1]["ratio"],1.,delta=.02)
        for r in rows:
            self.assertLess(abs(r["left_rate"]),.001)
            self.assertLess(r["left_rate"]*r["right_rate"],0.)
            self.assertLess(r["other_rate"],0.)
            if r["kind"]=="even":
                self.assertGreater(r["transverse_rate"],0.)
                self.assertEqual(r["branch"],"paired")
        for key,bad in [("bias",0.),("ratio",.1),("amplitude",0.),("left_rate",0.),
                        ("residual",.1),("translation_residual",.1),("paired_rate",1.),("other_rate",.1)]:
            copy_rows=copy.deepcopy(rows)
            copy_rows[0][key]=bad
            with self.assertRaises(ValueError):
                study.assemble(copy_rows)
        with self.assertRaises(ValueError):
            study.assemble(rows[:-1])
