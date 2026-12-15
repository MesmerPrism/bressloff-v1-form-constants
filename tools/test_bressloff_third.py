import base64
import json
from pathlib import Path
import unittest

from bressloff_competition import domain, em
import numpy as np

import bressloff_third as third


ROOT = Path(__file__).resolve().parents[1]


class ThirdTest(unittest.TestCase):
    def test_center_keeps_nonrepeating_waves(self):
        c = domain("odd", 9, 1.05)
        x, y = 2*np.pi*np.indices((27, 27))/27
        x, y = x+2.17, y-0.18
        v, w, z = [axis[2] for axis in em.star(c)]
        u = (np.cos(3*x)[..., None]*v + np.cos(3*y)[..., None]*w
             + np.cos(4*x+y)[..., None]*z)
        centered, shift = third.center(c, u)
        inverse = np.roll(centered[::-1, ::-1], (1, 1), axis=(0, 1))
        np.testing.assert_allclose(centered, inverse, atol=1.e-12)
        np.testing.assert_allclose(third.translate(centered, -shift), u, atol=1.e-12)

    def test_rejects_wrong_saved_power_and_preview(self):
        archive = json.loads((ROOT/"reports/bressloff-competition.json").read_bytes())
        run = next(t for t in archive["trials"] if t["kind"] == "odd"
                   and t["period_factor"] == 1.05)["runs"][0]
        third.verify(run, run["trace"], run["field"])
        with self.assertRaises(ValueError):
            third.verify(run, run["trace"], dict(run["field"], xy_i8=""))
        with self.assertRaises(ValueError):
            third.verify(run, run["trace"][:-1], run["field"])
        altered = json.loads(json.dumps(run["trace"]))
        altered[-1]["peaks"][2]["share"] += .001
        with self.assertRaises(ValueError):
            third.verify(run, altered, run["field"])

    def test_preview_only_restart_finds_same_waves(self):
        archive = json.loads((ROOT/"reports/bressloff-competition.json").read_bytes())
        row = next(t for t in archive["trials"] if t["kind"] == "odd" and t["period_factor"] == 1.05)
        field = next(r["field"] for r in row["runs"] if r["seed"] == 11)
        moments = np.frombuffer(base64.b64decode(field["xy_i8"]), dtype=np.int8).reshape(39, 39, 2)
        q = 2*np.arange(24)*np.pi/24
        start = (moments @ np.stack([np.cos(q), np.sin(q)]))*(2*field["scale"]/127)
        c = row["domain"]
        u, _ = third.solve(c, third.center(c, start)[0])
        rhs = third.match.residual(u, em.build(c), row["mu"])
        self.assertLess(rhs, 1.e-10)
        np.testing.assert_allclose([w["share"] for w in third.peaks(c, u)[:5]],
                                   [.546957, .206973, .181434, .027745, .025420], atol=1.e-6)

    def test_aligned_preview_covers_full_grid(self):
        result = json.loads((ROOT/"reports/bressloff-third.json").read_bytes())
        self.assertEqual(result["trace"][-1]["time"], 72000)
        a, b = [np.frombuffer(base64.b64decode(result[k]["xy_i8"]), dtype=np.int8).astype(float)
                for k in ("field", "target")]
        self.assertEqual(len(b), 2*39*39)
        self.assertLess(np.linalg.norm(a-b)/np.linalg.norm(a), .01)
        self.assertNotEqual(result["target"]["xy_i8"], result["trials"][0]["field"]["xy_i8"])

    def test_stationary_solution_and_unrestricted_rates(self):
        result = json.loads((ROOT/"reports/bressloff-third.json").read_bytes())
        self.assertFalse(result["calibration_claim_allowed"])
        self.assertGreater(result["trials"][-1]["domain"]["n"], 39)
        for trial in result["trials"]:
            self.assertLess(trial["residuals"][-1], 5.e-12)
            self.assertGreater(trial["peaks"][2]["share"], .1)
            rates = trial["stability"]
            self.assertEqual(len(rates["translations"]), 2)
            self.assertLess(max(map(abs, rates["translations"])), 1.e-6)
            self.assertLess(rates["max_residual"], 1.e-9)
            self.assertLess(abs(trial["probe"]["observed"]-rates["leading"]), 1.e-8)
            self.assertLess(rates["leading"], -1.e-6)
            self.assertGreater(max(rates["translations"]), 0)
        self.assertLess(max(map(abs, result["trials"][-1]["stability"]["translations"])), 5.e-8)
        self.assertTrue(any(min(a["stability"]["translations"]) < 0 for a in result["phase_controls"]))
        self.assertLess(result["trace"][4]["relative_l2"], .002)
        self.assertGreater(result["trace"][-1]["off_cell_l2"], .2)
        self.assertLess(result["trace"][-1]["field_rhs"], result["trace"][4]["field_rhs"])
