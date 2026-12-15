import base64
import unittest

import bressloff_emergence as em
import bressloff_transients as tr
import numpy as np


class TransientsTest(unittest.TestCase):
    def test_require_amplitude_share_and_balance(self):
        rms = np.array([.0001, .05, .08, .08])
        share = np.array([1., .8, .79, .95])
        balance = np.array([1., .8, .99, .79])
        np.testing.assert_array_equal(tr.qualifies(rms, share, balance), [False, True, False, False])

    def test_window_excludes_gaps_and_marks_censoring(self):
        self.assertEqual(tr.windows([False, True, True, False, True], 10), [
            dict(first=10, last=20, span=10, through_end=False),
            dict(first=40, last=40, span=0, through_end=True)])
        self.assertEqual(tr.windows([False, False], 1), [])

    def test_control_and_domain(self):
        trial = tr.trial("below", em.setup("odd", 90), -em.EPS, em.SEEDS, 40)
        self.assertEqual(trial["summary"]["ever"], 0)
        self.assertIsNone(trial["summary"]["median_longest_span"])
        self.assertIsNone(trial["example"])
        with self.assertRaises(ValueError):
            tr.trial("test", em.setup("bulk", 120), em.EPS, em.SEEDS, 40)

    def test_independent_endpoint_agrees_with_existing_solver(self):
        c = em.setup("bulk", 90)
        runs = tr.trial("test", c, em.EPS, [11, 23], 400)["runs"]
        for row, ref in zip(runs, em.run(c, em.EPS, [11, 23], end=400), strict=True):
            self.assertEqual(row["seed"], ref["seed"])
            self.assertEqual(row["final"]["family"], ref["family"])
            self.assertAlmostEqual(row["final"]["rms"], ref["rms"][-1])
            self.assertAlmostEqual(row["final"]["balance"], min(ref["amplitudes"])/max(ref["amplitudes"]))

    def test_report_counts_and_previews(self):
        case = tr.trial("primary", em.setup("bulk", 90), em.EPS, range(1, 21), 1800)
        self.assertGreater(case["summary"]["ever"], 0)
        self.assertGreaterEqual(case["summary"]["ever_rms_001"], case["summary"]["ever"])
        self.assertLessEqual(case["summary"]["ever_balance_90"], case["summary"]["ever"])
        self.assertEqual(case["summary"]["ever"], sum(bool(r["windows"]) for r in case["runs"]))
        self.assertEqual(case["summary"]["through_end"], sum(
            r["final"]["family"] == "square" and r["final"]["rms"] >= .05 for r in case["runs"]))
        frames = case["example"]["frames"]
        self.assertEqual(frames[-1]["time"], 1800)
        self.assertIn("square", [frame["family"] for frame in frames])
        for frame in frames:
            self.assertEqual(len(base64.b64decode(frame["field"]["xy_i8"])), 9 * 9 * 2)
