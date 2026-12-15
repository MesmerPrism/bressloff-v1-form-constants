import json
from pathlib import Path
import unittest

from bressloff_hexagon import Hexagon
from bressloff_exchange import response
import bressloff_continuation as cont
import numpy as np


class ContinuationTest(unittest.TestCase):
    def test_fixed_amplitudes_and_full_residual(self):
        h = Hexagon("even", 13, 24)
        p = cont.seed(h, .00715, .014295, .000669)
        q = cont.correct(h, p, [1., 0.], .00715)
        self.assertAlmostEqual(q.x, .00715, places=10)
        self.assertAlmostEqual(q.y, .014293, places=5)
        f, _ = response(q.u, h.bias)
        error = h.c["critical_mu"]*(1+q.e)*h.apply(f)-q.u
        self.assertLess(abs(error).max(), 1.e-12)
        with self.assertRaises(ValueError):
            cont.correct(h, p, [0., 0.], 0.)

    def test_opposite_roll_crossings(self):
        for kind, x, e in (("bulk", .0196, .00037938), ("even", -.01283, .00024913)):
            h = Hexagon(kind, 13, 24)
            p = cont.seed(h, x, .0002, e)
            q = cont.correct(h, p, [0., 1.], .0002)
            self.assertAlmostEqual(q.y, .0002, places=10)
            self.assertLess(abs(q.x-x), .00005)
            self.assertLess(abs(q.e-e), 1.e-6)

    def test_predictor_respects_secant(self):
        h = Hexagon("bulk", 13, 24)
        a = cont.correct(h, cont.seed(h, .0196, .001, .00038), [0., 1.], .001)
        b = cont.correct(h, a, [0., 1.], .0015)
        d = cont.advance(h, a, b, .0005)
        v = b.xy-a.xy
        self.assertAlmostEqual(v@(d.xy-b.xy)/np.linalg.norm(v), .0005, places=10)

    def test_roll_limit_sign_and_distance(self):
        h = Hexagon("bulk", 21, 24)
        path, limit = cont.from_roll(h)
        self.assertGreater(path[0].x, 0)
        self.assertLess(limit["relative_l2"], 1.e-6)
        self.assertLess(abs(limit["transverse_rate"]), 1.e-9)
        self.assertLess(limit["paired_rate"], 0.)

    def test_bracket_hexagon_from_either_side(self):
        h = Hexagon("bulk", 25, 24)
        a = cont.correct(h, cont.seed(h, .0233, .0212, .0017), [1., -1.1], 0.)
        b = cont.correct(h, a, [1., -1.05], 0.)
        path = [a, b]
        junction = cont.junction(h, path, -1, (.0022, .0023))
        self.assertLess(junction["lower_rate"], 0.)
        self.assertGreater(junction["upper_rate"], 0.)
        self.assertLess(junction["relative_l2"], 1.e-6)
        self.assertLess(path[-1].x, path[-1].y)

    def test_gain_fold_and_two_sides(self):
        h = Hexagon("even", 13, 24)
        p = cont.correct(h, cont.seed(h, .009, .01335, .00064), [1., -.68], 0.)
        fold = cont.fold(h, p)
        self.assertTrue(.679 < fold["ratio"] < .680)
        self.assertLess(fold["lower_rate"], 0.)
        self.assertGreater(fold["upper_rate"], 0.)
        self.assertLess(fold["excess"], min(fold["side_excesses"]))

    def test_signed_tracks_and_refined_limits(self):
        data = json.loads((Path(__file__).resolve().parents[1]
                           /"reports"/"bressloff-continuation.json").read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        for kind in ("bulk", "even"):
            coarse, fine = [r for r in data["tracks"] if r["kind"] == kind]
            for grid in (coarse, fine):
                points = grid["positive"]+grid["negative"]
                self.assertLess(max(v["residual"] for v in points), 5.e-13)
                self.assertLess(max(v["yz_difference"] for v in points), 2.e-8)
                self.assertGreater(grid["positive"][-1]["excess"], .012)
                self.assertLess(grid["roll"]["relative_l2"], 1.e-6)
                self.assertGreater(min(v["x"] for v in grid["positive"]), 0.)
                self.assertLess(max(v["relative_l2"] for v in grid["hexagons"]), 1.e-6)
                if kind == "even":
                    self.assertLess(max(v["x"] for v in grid["negative"]), 0.)
                    self.assertGreater(grid["roll"]["transverse_rate"], 1.e-6)
                    self.assertLess(abs(grid["roll"]["paired_rate"]), 1.e-9)
                    self.assertLess(max(v["ratio"] for v in grid["positive"]), 2.)
                else:
                    self.assertEqual(len(grid["hexagons"]), 2)
                    self.assertGreater(grid["hexagons"][1]["lower_rate"], 0.)
                    self.assertLess(grid["hexagons"][1]["upper_rate"], 0.)
            if kind == "even":
                self.assertLess(abs(coarse["fold"]["ratio"]-fine["fold"]["ratio"]), 1.e-4)
            for a, b in zip(coarse["hexagons"], fine["hexagons"], strict=True):
                self.assertLess(abs(a["excess"]-b["excess"]), 1.e-8)
