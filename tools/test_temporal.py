import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from temporal import filters, drive, solve, compile_solver, CASES, compare, ROOT


class TemporalTests(unittest.TestCase):
    def test_dc_and_controls(self):
        for name in CASES:
            raw = drive(11, 256, "baseline", "native")
            y = drive(11, 256, name, "native")
            matched = drive(11, 256, name, "matched")
            amplitude = drive(11, 256, name, "amplitude")
            self.assertAlmostEqual(y.mean(), raw.mean(), places=12)
            self.assertAlmostEqual(matched.std(), raw.std(), places=12)
            self.assertAlmostEqual(amplitude.std(), y.std(), places=12)
            self.assertAlmostEqual(np.corrcoef(raw, amplitude)[0,1], 1)
            self.assertEqual(filters(name, 0), 1)

    def test_reference_wave_and_bandwidth(self):
        raw = drive(11, 128, "baseline", "native")
        self.assertEqual(len(raw), 256)
        self.assertAlmostEqual(raw[64], .8/(1+np.exp(-10)))
        self.assertLess(abs(filters("retinal", 40)), abs(filters("retinal", 11)))
        self.assertGreater(abs(filters("relay_10", 10)), abs(filters("relay_10", 40)))
        self.assertAlmostEqual(drive(8, 1024, "baseline", "native", .3).mean(), .24, places=10)

    def test_independent_integrator(self):
        prior = json.loads((ROOT/"reports/coupled-growth.json").read_bytes())["checks"]
        with tempfile.TemporaryDirectory() as tmp:
            solver = compile_solver(Path(tmp))
            for hz in [11,40]:
                ref = max((x for x in prior if x["frequency_hz"] == hz),
                          key=lambda x:x["steps_per_period"])
                n = ref["steps_per_period"]
                item = solve(solver, hz, drive(hz,n,"baseline","native"))
                self.assertEqual(item["mode"], ref["coupled"]["mode"])
                self.assertAlmostEqual(item["rate"],ref["coupled"]["rate_per_s"],places=7)

    def test_comparison(self):
        obs = {"geometry":[2,1,3]}
        score = compare([3,5,8],[-1,-3,1],obs)
        self.assertEqual(score["peak_hz"], 8)
        self.assertEqual(score["rho"]["geometry"],1)
        self.assertRaises(ValueError, compare, [3,5,8],[1,1,1],obs)
