import json
import unittest

import numpy as np
import bressloff_arc_refinement as study


class RefinementTests(unittest.TestCase):
    def test_refined_paths(self):
        data=json.loads((study.b.ROOT/"reports/bressloff-arc-refinement.json").read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual([r["n"] for r in data["four"]], [85,89,93,97])
        self.assertEqual([r["n"] for r in data["shifted"]], [87,91,95,99])
        for route in ("four","shifted"):
            for row in data[route]:
                for k in study.NAMES:
                    self.assertLess(row[k]["field"]["residual"],5.e-13)
                    if route=="shifted":
                        self.assertLess(row[k]["field"]["native_y"],0.)
                        self.assertGreater(row[k]["field"]["aligned_residual"],1.e-6)
                for pair in row["pairs"].values():
                    self.assertGreater(pair["translation_lower_bound"],1.e-4)
                    self.assertLessEqual(pair["translation_lower_bound"],pair["field"])
        self.assertFalse(data["rows"][1]["restart"]["solved"])
        self.assertLess(data["rows"][1]["pairs"]["returned_vs_lower"]["field"],1.e-9)
        self.assertIsNone(data["rows"][2]["restart"])
        self.assertLess(data["two_vs_four_89"]["lower"]["restart"]["field"],1.e-9)
        self.assertGreater(data["two_vs_four_89"]["lower"]["lower"]["field"],1.e-4)
        for k in study.NAMES:
            self.assertGreater(data["vs_direct_99"][k]["translation_lower_bound"],1.e-4)
            self.assertLess(data["shifted_from_95"][k]["distance"],1.e-9)
        for k in ("lower","returned"):
            self.assertLess(data["unshifted_from_97"][k]["distance_to_direct"],1.e-9)
        self.assertLess(data["four"][-1]["restart"]["field"]["ratio"],
                        data["four"][-1]["returned"]["field"]["ratio"])
        self.assertGreater(data["shifted"][-1]["restart"]["field"]["ratio"],
                           data["shifted"][-1]["returned"]["field"]["ratio"])

    def test_skipped_and_failed_transfers_are_different(self):
        trial = ({'solved':False,'failure':'Newton limit'}, None)
        samples = {'lower':{87:trial},'restart':{},'returned':{}}
        row, = study.tabulate(samples,[87])
        self.assertFalse(row['lower']['solved'])
        self.assertIsNone(row['returned'])
        self.assertIsNone(row['pairs']['lower_vs_restart'])
        self.assertEqual(study.crosscheck(samples,samples,87)['lower']['lower'],None)

    def test_half_cell_signs_and_involution(self):
        i,j=np.indices((17,17))*2*np.pi/17
        x,y,z=np.cos(i),np.cos(j),np.cos(i+j)
        wave=np.stack([x,y,z],axis=2)
        shifted=study.half_cell(wave)
        np.testing.assert_allclose(shifted,np.stack([x,-y,-z],axis=2),atol=5.e-15)
        np.testing.assert_allclose(study.half_cell(shifted),wave,atol=5.e-15)
        self.assertAlmostEqual(study.grid.phase_bound(wave,shifted),0.)
        with self.assertRaises(ValueError):
            study.half_cell(np.zeros((8,8,2)))

    def test_native_residual_for_negative_pair(self):
        h=study.cell(17)
        h0=study.b.Solver(h)
        point=study.b.restart(h0,study.b.anchors("small"))[-1]
        u=study.half_cell(point.u)
        with self.assertRaises(ArithmeticError):
            study.shifted_observation(h,u,point.e)
        v=h0.correct(u,point.e).u
        obs=study.shifted_observation(h,v,point.e)
        self.assertLess(obs["native_y"],0.)
        self.assertAlmostEqual(obs["native_y"],-obs["y"])
        self.assertLess(obs["residual"],5.e-13)
        self.assertGreater(obs["aligned_residual"],obs["residual"])

    def test_terminal_failure_is_preserved(self):
        calls = []

        def trial(n, previous, obs):
            calls.append(n)
            if n == 89:
                return dict(solved=False, failure="Newton limit"), None
            return dict(solved=True, field=dict(n=n)), n

        results = study.follow(85, dict(n=85), trial)
        self.assertEqual(calls, [87, 89])
        self.assertEqual(results[87][1], 87)
        self.assertIsNone(results[89][1])
        self.assertEqual(results[89][0]["failure"], "Newton limit")

    def test_anchor_rejects_wrong_grid_or_values(self):
        target = study.reference()
        self.assertEqual(set(target), {"lower", "restart", "returned"})
        for u in (np.zeros((85, 85, 24)), np.zeros((85, 85, 48)),
                  np.full((85, 85, 48), np.nan)):
            with self.assertRaises((ValueError, ArithmeticError)):
                study.validate(u, 85, target["restart"])

    def test_no_phantom_distance_for_missing_or_duplicate_fields(self):
        wave = np.cos(np.arange(15)*2*np.pi/15)[:,None,None]*np.ones((1,15,2))
        state = (dict(solved=True, field=dict(x=.5, excess=.1)), wave)
        missing = (dict(solved=False, failure="Newton limit"), None)
        self.assertIsNone(study.distance(state, missing))
        self.assertEqual(study.distance(state, state)["translation_lower_bound"], 0.)
        different = (dict(solved=True, field=dict(x=.45, excess=.1)), .9*wave)
        self.assertAlmostEqual(study.distance(different, state)["translation_lower_bound"], .1)
