import json
from pathlib import Path
import unittest

import numpy as np

from bressloff_emergence import build, initial, setup, step
from bressloff_periodic import orbit, periodic_step, predict, trial


class PeriodicTest(unittest.TestCase):
    def test_exact_zero_drive_path(self):
        for kind in ("even", "odd"):
            c = setup(kind, 120)
            k = build(c)
            mu = c["critical_mu"]*1.012
            a = initial(c, (11, 23))
            b = a.copy()
            for i in range(32):
                a = step(a, k, mu, .5, 0.)
                b = periodic_step(b, k, mu, i*.5, .5, 0., 8.)
            np.testing.assert_array_equal(a, b)

    def test_exact_orbit_equation(self):
        for t in (0., .5, 1., 3., 7.):
            amp, period = .25, 4.
            z = orbit(t, amp, period)
            velocity = (orbit(t+1e-5, amp, period)-orbit(t-1e-5, amp, period))/2e-5
            self.assertAlmostEqual(velocity, -z+amp*np.cos(2*np.pi*t/period), places=9)

    def test_equal_orbit_amplitude(self):
        rates = [predict(.012, .15*np.hypot(1., 2*np.pi/p), p) for p in (4., 8., 16.)]
        self.assertLess(np.ptp(rates), 1e-13)
        self.assertAlmostEqual(predict(.012, 0., 8.), .012)
        self.assertLess(predict(-.012, .25, 4.), -.012)

    def test_direct_nonlinear_growth_and_decay(self):
        for period in (4., 16.):
            row = trial("even", .012, .25, period, .0625)
            self.assertEqual(row["observed_rate"] > 0., period == 4.)
            self.assertLess(abs(row["predicted_rate"]-row["observed_rate"]), 1.e-4)

    def test_saved_step_control_and_benchmark(self):
        path = Path(__file__).resolve().parents[1]/"reports/bressloff-periodic.json"
        data = json.loads(path.read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(len(data["controls"]), 2)
        for control in data["controls"]:
            self.assertEqual(control["max_field_error"], 0.)
            self.assertLess(control["saved_rms_error"], 1e-8)
            self.assertLess(control["saved_amplitude_error"], 1e-8)
            self.assertLess(control["critical_gain_error"], 1e-10)
        self.assertEqual(len(data["rows"]), 54)
        groups = {}
        for row in data["rows"]:
            key = row["kind"], row["protocol"], row["excess"], row["period"]
            groups.setdefault(key, []).append(row)
            self.assertGreater(row["predicted_rate"]*row["observed_rate"], 0.)
            self.assertLess(row["predicted_rate"], row["excess"])
        self.assertEqual(len(groups), 18)
        for runs in groups.values():
            a, b, c = sorted(runs, key=lambda x: -x["dt"])
            self.assertLess(c["rate_error"], 1e-5)
            self.assertLess(c["rate_error"], b["rate_error"]/3)
            self.assertLess(b["rate_error"], a["rate_error"]/3)
        root = data["crossing"]
        self.assertAlmostEqual(predict(root["excess"], root["amplitude"], root["period"]), 0.)


if __name__ == "__main__":
    unittest.main()
