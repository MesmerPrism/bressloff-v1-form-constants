import json
import math
import unittest
from pathlib import Path

import bressloff_emergence as em
import bressloff_transients as tr
import bressloff_episode_grid as grid


REPORTS = Path(__file__).resolve().parents[1] / "reports"


class EpisodeGridTest(unittest.TestCase):
    def test_equal_counts_can_mask_different_seeds(self):
        def run(seed, spans, label="roll"):
            return dict(seed=seed, windows=[dict(span=s, through_end=False) for s in spans],
                        final=dict(family=label))

        base = [run(11, [0]), run(23, []), run(37, [20, 120]), run(53, [])]
        changed = [run(37, [90]), run(53, []), run(23, [40]), run(11, [], "mixed")]
        summary = grid.summarize(base, changed)
        self.assertEqual(summary["ever"], 2)
        self.assertEqual(summary["median_longest_span"], 65)
        self.assertEqual(summary["both"], 1)
        self.assertEqual(summary["lost"], 1)
        self.assertEqual(summary["gained"], 1)
        self.assertEqual(summary["disagreements"], 2)
        self.assertEqual(summary["median_span_delta"], -30)
        self.assertEqual(summary["max_abs_span_delta"], 30)
        self.assertEqual(summary["endpoint_disagreements"], 1)
        self.assertEqual(summary["endpoints"], {"roll": 3, "mixed": 1})
        with self.assertRaises(ValueError):
            grid.summarize(base, changed[:-1])
        with self.assertRaises(ValueError):
            grid.summarize(base, changed + [changed[0]])

    def test_detuning_keeps_gain_and_changes_linear_clock(self):
        seeds = [11, 23]
        row = grid.trial("odd", "shorter", seeds, 40)
        c = em.setup("odd", 90, scale=1/.95)
        self.assertAlmostEqual(row["mu"], 1.012 * c["critical_mu"])
        self.assertAlmostEqual(row["linear_rate"], .01171464584, places=8)
        self.assertAlmostEqual(row["growth_times"], 40 * math.log1p(
            row["linear_rate"] + .5 * row["linear_rate"]**2))
        for run, ref in zip(row["runs"], em.run(c, .012, seeds, end=40), strict=True):
            self.assertAlmostEqual(run["final"]["rms"], ref["rms"][-1], places=12)
        refined = grid.trial("odd", "refined", seeds, 40)
        self.assertAlmostEqual(refined["linear_rate"], .012)
        expected = tr.trial("test", em.setup("odd", 90, n=13), .012, seeds, 40)
        self.assertEqual(refined["runs"], expected["runs"])

    def test_report_pairs_fields_separately_and_handles_no_episodes(self):
        data = grid.report([11], 20)
        self.assertEqual(len(data["trials"]), 12)
        for summary in data["totals"].values():
            self.assertEqual(summary["count"], 3)
            self.assertEqual(summary["ever"], 0)
            self.assertIsNone(summary["median_longest_span"])
            self.assertIsNone(summary["median_span_delta"])
            self.assertIsNone(summary["max_abs_span_delta"])

    def test_primary_episodes_match_existing_transient_report(self):
        transient = json.loads((REPORTS/"bressloff-transients.json").read_bytes())
        data = json.loads((REPORTS/"bressloff-episode-grid.json").read_bytes())
        reference = {row["domain"]["kind"]: row for row in transient["trials"]
                     if row["test"] == "primary"}
        self.assertEqual(len(data["trials"]), 12)
        self.assertEqual(data["thresholds"], transient["thresholds"])
        self.assertEqual(data["sample_interval"], transient["sample_interval"])
        for row in data["trials"]:
            baseline = reference[row["kind"]]
            self.assertEqual(data["end"], baseline["end"])
            self.assertEqual(data["dt"], baseline["dt"])
            self.assertAlmostEqual(row["mu"], baseline["domain"]["critical_mu"] * 1.012)
            self.assertAlmostEqual(row["fundamental_q"] * row["period_factor"],
                                   baseline["domain"]["critical_q"])
            self.assertEqual([r["seed"] for r in row["runs"]], list(tr.SEEDS))
            if row["test"] == "primary":
                for run, ref in zip(row["runs"], baseline["runs"], strict=True):
                    self.assertEqual(run["windows"], ref["windows"])
                    self.assertEqual(run["final"]["family"], ref["final"]["family"])
                    self.assertAlmostEqual(run["final"]["rms"], ref["final"]["rms"])
        self.assertEqual(data["totals"]["primary"]["ever"], 24)
        for label, totals in data["totals"].items():
            fields = [t for t in data["trials"] if t["test"] == label]
            self.assertEqual({row["kind"] for row in fields}, set(reference))
            self.assertEqual(totals["count"], 96)
            self.assertEqual(totals["ever"], 24 - totals["lost"] + totals["gained"])
            self.assertEqual(totals["disagreements"], totals["lost"] + totals["gained"])
            self.assertEqual(sum(totals["endpoints"].values()), 96)
            for key in ("ever", "through_end", "rolls", "lost", "gained", "endpoint_disagreements"):
                self.assertEqual(totals[key], sum(t["summary"][key] for t in fields))

    def test_refinement_preserves_windows_and_shorter_period_has_one_isolated_sample(self):
        data = json.loads((REPORTS/"bressloff-episode-grid.json").read_bytes())
        windows = {test: {(row["kind"], run["seed"]): run["windows"]
                          for row in data["trials"] if row["test"] == test for run in row["runs"]}
                   for test in data["totals"]}
        self.assertEqual(windows["refined"], windows["primary"])
        for test, pairs in windows.items():
            isolated = []
            for key, episodes in pairs.items():
                self.assertEqual(bool(episodes), bool(windows["primary"][key]))
                if episodes and max(w["span"] for w in episodes) == 0:
                    isolated.append(key)
            self.assertEqual(isolated, [("odd", 70)] if test == "shorter" else [])
            self.assertEqual(data["totals"][test]["rolls"], 96)
