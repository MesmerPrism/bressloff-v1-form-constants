import json
import unittest

import bressloff_arc_grid as grid
import numpy as np


class ArcGridTest(unittest.TestCase):
    def test_reference_discriminates_two_states(self):
        baseline = grid.reference()
        self.assertAlmostEqual(baseline["lower"]["ratio"], .01293465, places=7)
        self.assertAlmostEqual(baseline["restart"]["ratio"], .02020788, places=7)
        grid.check(baseline["lower"], baseline["lower"])
        for change in (baseline["restart"], {"residual": 1.e-6}, {"mode_rms": .003},
                       {"x": float("nan")}, {"excess": .11}):
            with self.assertRaises(ValueError):
                grid.check(dict(baseline["lower"], **change), baseline["lower"])

    def test_translation_bound_detects_amplitude_not_phase(self):
        x = np.arange(15)*2*np.pi/15
        wave = np.cos(x)[:, None, None]*np.ones((1, 15, 2))
        shifted = np.roll(wave, 4, axis=0)
        self.assertLess(grid.phase_bound(wave, shifted), 1.e-12)
        self.assertAlmostEqual(grid.phase_bound(.8*wave, shifted), .2)

    def test_full_fourier_vector_includes_orthogonal_component(self):
        x = np.arange(15)*2*np.pi/15
        z = np.cos(x)[:, None, None]*np.ones((1, 15, 1))
        u = z*np.array([1., .3])
        v = z*np.array([1., 0.])
        meta = dict(x=.5, excess=.10)
        pair = grid.compare(u, v, meta, meta)
        self.assertAlmostEqual(pair["field"], .3)
        self.assertAlmostEqual(pair["wave"], .3)
        self.assertAlmostEqual(pair["projection"], 0.)
        self.assertAlmostEqual(pair["translation_lower_bound"], .3)

    def test_report_tracks_both_prolongations(self):
        data = json.loads((grid.b.ROOT/"reports/bressloff-arc-grid.json").read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertGreater(data["baseline"]["pair"]["translation_lower_bound"], .008)
        self.assertEqual(len(data["grids"]), 2)
        first, second = data["grids"]
        self.assertGreater(first["pair"]["translation_lower_bound"], .007)
        self.assertGreater(first["pair"]["wave"], .30)
        self.assertTrue(second["lower"]["solved"])
        self.assertFalse(second["restart"]["solved"])
        self.assertLess(data["direct_vs_staged"]["lower"]["field"], 1.e-10)
        self.assertLess(data["direct_vs_staged"]["lower"]["wave"], 1.e-9)
        self.assertGreater(data["refinements"]["lower"]["wave"], .07)
        self.assertFalse(data["via_85"]["restart"]["solved"])
        for delta in [data["baseline"]["pair"], first["pair"], data["direct_vs_staged"]["lower"]]:
            if "translation_lower_bound" in delta:
                self.assertLessEqual(delta["translation_lower_bound"], delta["field"])
        for row in data["grids"]:
            self.assertGreater(row["n"], 81)
            for name in ("lower", "restart"):
                item = row[name]
                self.assertGreater(item["initial_residual"], 0.)
                if item["solved"]:
                    self.assertLess(item["field"]["residual"], 5.e-13)
                    self.assertEqual(item["correction"]["previous_n"], 81)
                    self.assertEqual(item["correction"]["n"], row["n"])
                else:
                    self.assertTrue(item["failure"])
            if all(row[k]["solved"] for k in ("lower", "restart")):
                pair = row["pair"]
                self.assertLessEqual(pair["translation_lower_bound"], pair["field"]+1.e-12)
            else:
                self.assertIsNone(row["pair"])
        self.assertEqual(set(data["via_85"]), {"lower", "restart"})
        for k, stage in data["via_85"].items():
            self.assertTrue(data["grids"][0][k]["solved"])
            comparable = data["grids"][1][k]["solved"] and stage["solved"]
            self.assertEqual(data["direct_vs_staged"][k] is not None, comparable)
            if stage["solved"]:
                self.assertEqual(stage["correction"]["previous_n"], 85)
                self.assertEqual(stage["correction"]["n"], 99)
                self.assertLess(stage["field"]["residual"], 5.e-13)
            else:
                self.assertTrue(stage["failure"])
        self.assertEqual(data["via_85_pair"] is not None,
                         all(r["solved"] for r in data["via_85"].values()))
