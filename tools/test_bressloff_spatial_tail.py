import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import bressloff_spatial_tail as tail


ROOT = Path(__file__).parents[1]


class SpatialTailTests(unittest.TestCase):
    def test_tracked_budget_loader_returns_five_shared_field_m96_points(self):
        series, source_hash, checks = tail.load_budget_records(
            ROOT / "reports/bressloff-cross-budget.json",
            ROOT / "reports/bressloff-refinement-budget.json",
        )
        self.assertEqual({r.n for r in series["first"]}, {243, 279, 315, 351, 387})
        self.assertEqual({r.n for r in series["neighbor"]}, {243, 279, 315, 351, 387})
        self.assertTrue(len(source_hash) == 64)
        self.assertEqual(checks["m"], 96)
        self.assertEqual(checks["n_spacing"], 36)
        self.assertTrue(all(r.uncertainty > 0 for rows in series.values() for r in rows))

    def test_five_point_fit_has_hindcasts_and_explicit_nonconstant_tails(self):
        records = [
            tail.RateRecord(243, "first", -3.8847e-7, 4e-12, 2e-12),
            tail.RateRecord(279, "first", -3.8791e-7, 3e-12, 2e-12),
            tail.RateRecord(315, "first", -3.8748e-7, 5e-12, 2e-12),
            tail.RateRecord(351, "first", -3.8716e-7, 5e-12, 2e-12),
            tail.RateRecord(387, "first", -3.8690e-7, 5e-12, 2e-12),
        ]
        result = tail.fit_rate_models(records, target_n=423)
        self.assertEqual({h["target_n"] for h in result["hindcasts"]}, {351, 387})
        for fit in result["fits"]:
            self.assertIn("remaining_to_target", fit)
            self.assertIn("remaining_to_asymptote", fit)
        self.assertEqual(result["primary_model"], "inverse")
        self.assertEqual(set(result["asymptotic_tails"]), {"constant", "power", "inverse"})

    def test_score_rejects_nan_and_invalid_intervals(self):
        with self.assertRaises(ValueError):
            tail.score_observation(float("nan"), [-1.0, 1.0], 0.0)
        with self.assertRaises(ValueError):
            tail.score_observation(0.0, [1.0, -1.0], 0.0)
        with self.assertRaises(ValueError):
            tail.score_observation(0.0, [-1.0, 1.0], float("nan"))

    def test_score_returns_primary_observation_error(self):
        score = tail.score_observation(-3.86e-7, [-3.9e-7, -3.8e-7], -3.85e-7)
        self.assertEqual(score["status"], "inside_prediction_interval")
        self.assertAlmostEqual(score["signed_error"], 1e-9)


if __name__ == "__main__":
    unittest.main()
