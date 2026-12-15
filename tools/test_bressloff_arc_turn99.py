import json
import unittest

import bressloff_arc_turn99 as study
import numpy as np


class Turn99Tests(unittest.TestCase):
    def test_refuse_wrong_tangent_direction(self):
        w = np.array([0., .1])
        q = np.array([.01, .1])
        t = np.array([1., 0.])
        for a,b in [((w,t),(q,t)), ((q,t),(w,-t))]:
            with self.assertRaises(ValueError):
                study.meet(None,a,b)

    def test_ordered_trace(self):
        data = json.loads((study.b.ROOT/"reports/bressloff-arc-turn99.json").read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        rows = data["branch"]
        self.assertEqual(len(rows),20)
        self.assertAlmostEqual(rows[0]["ratio"],.01705604,places=7)
        self.assertAlmostEqual(rows[-1]["ratio"],.01691174,places=7)
        self.assertTrue(all(r["residual"]<5.e-13 and r["tangent_error"]<1.e-8
                            and r["native_y"]<0 for r in rows+data["return_path"]))
        self.assertTrue(all(r["alignment"]>.8 and r["step"]>0 for r in rows[1:]))
        self.assertTrue(all(r["de_ds"]<0 for r in rows[:11]))
        self.assertTrue(all(r["de_ds"]>0 for r in rows[11:]))
        self.assertLess(data["join"]["relative_l2"],1.e-8)
        self.assertLess(data["join"]["alignment"],-.99999)
        self.assertEqual(data["return_comparison"]["excess"],rows[11]["excess"])
        self.assertGreater(data["return_comparison"]["translation_lower_bound"],1.e-5)
        self.assertTrue(all(r["signed_mirror"]<0 for r in rows))
        self.assertTrue(all(r["signed_mirror"]>0 for r in data["return_path"]))
        self.assertLess(data["reverse_check"][-2]["de_ds"],0.)
        self.assertGreater(data["reverse_check"][-1]["de_ds"],0.)
        self.assertAlmostEqual(min(r["excess"] for r in rows),
                               min(r["excess"] for r in data["reverse_check"]),places=6)
