import json
import unittest

from bressloff_continuation import Hexagon, residual
import bressloff_beyond as beyond
import numpy as np


class BeyondTests(unittest.TestCase):
    def test_corrector_matches_both_archived_arms(self):
        sheet = Hexagon("even", 19, 48)
        calc = beyond.Solver(sheet)
        for arm in ("small", "large"):
            first, last = beyond.anchors(arm)
            a, b = beyond.restart(calc, (first, last))
            for p, ref in zip((a, b), (first, last)):
                self.assertLess(residual(sheet, p.u, p.e), 5.e-13)
                np.testing.assert_allclose(p.xy, [ref["x"], ref["y"]], atol=2.e-9, rtol=0.)

    def test_fixed_gain_and_field_refinement(self):
        h = Hexagon("even", 17, 24)
        calc = beyond.Solver(h)
        a, b = beyond.restart(calc, beyond.anchors("small"))
        p = calc.advance(a, b, .015)
        self.assertEqual(p.e, .015)
        self.assertLess(residual(h, p.u, p.e), 5.e-13)
        self.assertGreater(p.x, .001)
        self.assertGreater(p.y, b.y)
        with self.assertRaises(ValueError):
            calc.advance(b, b, .02)

    def test_sampled_trigonometric_wave_alignment(self):
        def wave(n, m):
            i, j, k = np.indices((n, n, m))
            return np.cos(2*np.pi*((3*i-2*j)/n+k/m))
        self.assertLess(beyond.distance(wave(17, 24), wave(25, 48)), 1.e-12)
        self.assertAlmostEqual(beyond.distance(.8*wave(17, 24), wave(25, 48)), .2)

    def test_reflection_and_projection_do_not_hide_an_orthogonal_wave(self):
        h = Hexagon("even", 17, 24)
        p = beyond.seed(h, .02, .05, .01)
        self.assertLess(beyond.mirror_error(p.u), 1.e-12)
        self.assertAlmostEqual(beyond.mode_rms(p.u), .02, places=12)
        bounds = beyond.bounds(h, p.u)
        self.assertAlmostEqual(bounds["no_x_wave"], .02/np.sqrt(.0054))
        self.assertAlmostEqual(bounds["equal"], np.sqrt(.0006/.0054))
        self.assertAlmostEqual(bounds["roll"], np.sqrt(.0029/.0054))
        extra = 2*.03*np.cos(2*np.pi*np.arange(h.n)/h.n)[:, None, None]
        # A constant angular vector need not be exactly orthogonal here.
        axial = h.waves[0].real.reshape(p.u.shape)
        extra = extra-2*axial*np.mean(extra*axial)
        extra *= .03*np.sqrt(2)/np.sqrt(np.mean(extra**2))
        u = p.u+extra
        self.assertAlmostEqual(np.mean(axial*u), .02, places=12)
        self.assertAlmostEqual(beyond.mode_rms(u), np.hypot(.02, .03), places=12)
        perturbed = u+.01*h.waves[1].real.reshape(u.shape)
        self.assertGreater(beyond.mirror_error(perturbed), .01)

    def test_matched_gains_and_resolved_arms(self):
        data = json.loads((beyond.ROOT/"reports/bressloff-beyond.json").read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertGreaterEqual(len(data["tracks"]), 3)
        for track in data["tracks"]:
            self.assertEqual([p["excess"] for p in track["small"]],
                             [p["excess"] for p in track["large"]])
            self.assertAlmostEqual(track["large"][-1]["excess"], .15)
            for row in track["small"]+track["large"]:
                self.assertLess(row["residual"], 5.e-13)
                self.assertGreaterEqual(row["mode_rms"]+1.e-12, abs(row["x"]))
            self.assertGreater(min(r["ratio"] for r in track["large"]), 1.5)
            self.assertLess(max(r["ratio"] for r in track["small"]), .05)
        self.assertEqual(len(data["checks"]), 8)
        self.assertFalse(data["unresolved"])
        self.assertGreater(max(r["n"] for r in data["checks"]), data["tracks"][-1]["n"])
        for row in data["checks"]:
            self.assertGreater(row["relative_l2"], 0.)
            self.assertLess(row["residual"], 5.e-13)
        small = {r["excess"]: r for r in data["checks"] if r["n"] == 81 and r["arm"] == "small"}
        self.assertLess(small[.06]["relative_l2"], .001)
        self.assertGreater(small[.10]["relative_l2"], .005)
        self.assertGreater(small[.10]["ratio"], .018)
        for r in data["comparisons"]:
            if r["excess"] == .10:
                if r["previous_m"] == 24:
                    self.assertLess(r["relative_l2"], .00003)
                else:
                    self.assertGreater(r["relative_l2"], .01)
