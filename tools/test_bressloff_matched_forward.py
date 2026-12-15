import json
from pathlib import Path
import unittest

import numpy as np
import bressloff_matched_forward as study


class MatchedForwardTests(unittest.TestCase):
    def test_strict_guard_rejects_phase_jump(self):
        class H:
            waves = np.eye(3)
        self.assertTrue(study.strict_guard(H, np.ones(3), 0.)["passed"])
        self.assertFalse(study.strict_guard(H, -np.ones(3), 0.)["passed"])
        self.assertFalse(study.strict_guard(H, np.zeros(3), 0.)["passed"])

    def test_both_matched_gains(self):
        folder = Path(__file__).resolve().parents[1]/"reports"
        matched = json.loads((folder/"bressloff-matched-forward.json").read_bytes())
        forward = json.loads((folder/"bressloff-switched-forward.json").read_bytes())
        last = matched["last_match"]
        self.assertEqual(last["gain"], forward["steps"][-1]["attained_gain"])
        self.assertEqual(last["forward_sha256"],forward["retained"]["endpoint"]["sha256"])
        prev = study.START_GAIN
        for step in matched["steps"]+last["steps"]:
            gain = step.get("gain",step.get("attained_gain"))
            self.assertTrue(0 < gain - prev <= study.MAX_STEP+1e-15)
            self.assertTrue(step["guard"]["passed"])
            self.assertLess(step["checks"]["residual_7n_independent"],1.5e-12)
            prev = gain
        self.assertEqual(prev,study.LAST_GAIN)
        for step, orbit in ((matched["steps"][-1],matched["orbit_distance_1024"]),
                            (last["steps"][-1],last["orbit_distance_1024"])):
            self.assertGreater(orbit["global_lower"], .5)
            self.assertLess(orbit["global_upper"]-orbit["global_lower"], .0001)
            if "rms" in step:
                self.assertAlmostEqual(orbit["reference_rms"],step["rms"])
