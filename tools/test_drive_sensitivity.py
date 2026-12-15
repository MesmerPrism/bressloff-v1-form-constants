"""Checks on the exploratory local coupled-drive diagnostic."""
import json
from pathlib import Path
import unittest

import numpy as np

from coupled_growth import operators
from drive_sensitivity import ROOT, symbols, settle, classify, settings, analyze, BASELINE


class DriveTests(unittest.TestCase):
    def test_baseline_fourier_symbols(self):
        expected = operators()
        for a, b in zip(symbols(), expected):
            np.testing.assert_allclose(a, b, atol=1e-12)

    def test_locking_and_exchange_of_phase(self):
        x = np.array([[.3, .2], [.4, .25]] * 9)
        history = np.stack((x, np.roll(x, 1, axis=0), x+.05, x+.1), axis=1)
        history[-1, -1] += .02
        self.assertEqual(classify(history), ([2, 2, 2, 0], [0, 0, 1, None]))

    def test_equal_mean_controls(self):
        rows = [r for r in settings() if r["family"] == "equal_mean_duty"]
        self.assertGreaterEqual(len(rows), 4)
        np.testing.assert_allclose([r["mean_input"] for r in rows], BASELINE["mean_input"])

    def test_baseline_lock(self):
        for hz in (11, 40):
            history = settle(hz, [BASELINE], 128)
            locks, groups = classify(history[:, 0])
            self.assertEqual(locks[0], 1)
            self.assertEqual(len(set(groups)), 1)

    def test_reconstruct_growth(self):
        baseline = json.loads((Path(__file__).resolve().parents[1] /
                               "reports/coupled-growth.json").read_bytes())
        for hz in (11, 40):
            row = analyze(hz, [BASELINE], 128)[0]
            ref = next(r for r in baseline["checks"] if r["frequency_hz"] == hz
                       and r["steps_per_period"] == 128)
            for tag in ("rule", "coupled"):
                self.assertAlmostEqual(row[tag]["four_second_rate"], ref[tag]["rate_per_s"],
                                       delta=.01)

    def test_slow_transient_is_not_a_subharmonic(self):
        x = np.array([[.3, .2], [.300001, .2]] * 9)
        self.assertEqual(classify(x[:, None]), ([0], [None]))

    def test_report_and_refinement(self):
        report = json.loads((ROOT/"reports/drive-sensitivity.json").read_bytes())
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(len(report["rows"]), len(settings()))
        self.assertLess(max(v["absolute_error"] for v in report["baseline_checks"]), 1.e-10)
        self.assertLess(report["excluded_rate_bound_per_s"], -40.)
        for arm in ("rule", "coupled"):
            pairs = np.array([[v["finite"][arm]["rate_per_s"] for v in row["frequencies"]]
                              for row in report["rows"]])
            self.assertTrue(np.all(pairs > report["excluded_rate_bound_per_s"]))
            a, b = pairs.T
            self.assertEqual(int(((a > 0.) & (b <= 0.)).sum()),
                             report["summary"]["all"][arm]["only_11"])
            for check in report["refinement"]["checks"]:
                self.assertLess(abs(check["rate_change"][arm]), .001)
        self.assertEqual(report["summary"]["all"]["coupled"]["only_11"], 0)

    def test_large_starts(self):
        rows = json.loads((ROOT/"reports/drive-sensitivity.json").read_bytes())["nonlinear_11_hz"]
        for steps in (64, 128):
            batch = [r for r in rows if r["steps_per_period"] == steps]
            self.assertEqual(len(batch), 10)
            self.assertTrue(all(r["initial_sd"] > .15 for r in batch))
            self.assertTrue(all(r["last_four_mean_sd"] < 1.e-10 for r in batch
                                if r["setting"] == BASELINE))
            self.assertTrue(any(r["last_four_mean_sd"] > .01 for r in batch))
