import json
import unittest
from pathlib import Path

import numpy as np

import bressloff_angular_correct as correct


class AngularCorrectionTests(unittest.TestCase):
    def test_parseval_low_high_split(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal((5, 5, 96))
        result = correct.angular_rms(x)
        self.assertLess(result["parseval_error"], 1e-12)
        self.assertAlmostEqual(result["rms"] ** 2, result["low_rms"] ** 2 + result["high_rms"] ** 2, places=12)

    def test_projection_and_relative_norm(self):
        original = np.zeros((3, 3, 48))
        refined = np.zeros((3, 3, 96))
        refined[..., ::2] = original
        check = correct.independent_projection_check(refined, original)
        self.assertEqual(check["coarse_max"], 0.)
        self.assertEqual(check["coarse_relative_l2"], 0.)
        self.assertTrue(check["finite"])

    def test_report_metadata_and_no_stability_claim(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "bressloff-angular-correct.json"
        if not path.exists():
            self.skipTest("correction replay has not produced its report")
        data = json.loads(path.read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertTrue(data["stationary_solve_performed"])
        self.assertFalse(data["stability_claim_allowed"])
        self.assertEqual(data["m"], 96)
        self.assertEqual(data["n"], 279)
        self.assertIn("fresh_map_validation", data)
        self.assertIn("preconditioner", data)
        self.assertEqual(data["solver"], "alternative")
        self.assertEqual(data["actual_field_sha256"], data["source_sha256"])
        self.assertNotEqual(data["actual_field_sha256"], data["upstream_source_sha256"])

    def test_anderson_candidate_has_finite_small_history(self):
        rng = np.random.default_rng(7)
        states = [rng.standard_normal((2, 2, 4)) for _ in range(3)]
        residuals = [rng.standard_normal((2, 2, 4)) for _ in range(3)]
        candidate, history = correct.anderson_candidate(states[-1], residuals[-1], states, residuals)
        self.assertEqual(history, 2)
        self.assertEqual(candidate.shape, states[-1].shape)
        self.assertTrue(np.isfinite(candidate).all())

    def test_preconditioned_delta_identity_limit(self):
        residual = np.ones((2, 2, 4))
        slope = np.zeros_like(residual)
        local = np.eye(4)
        delta = correct.preconditioned_delta(residual, slope, local, 0.995)
        np.testing.assert_allclose(delta, residual)

    def test_scaled_type2_uses_relative_regularizer(self):
        rng = np.random.default_rng(8)
        x = rng.standard_normal((2, 2, 4))
        d0 = 1e-8 * rng.standard_normal((2, 2, 4))
        d1 = d0 + 1e-9 * rng.standard_normal((2, 2, 4))
        candidate, history, regularizer = correct.scaled_type2_candidate(
            x, d1, [x, x + d0], [d0, d1], memory=6)
        self.assertEqual(history, 1)
        self.assertGreater(regularizer, 0.)
        self.assertTrue(np.isfinite(candidate).all())

    def test_alternative_call_bound_is_distinct_from_primary_bound(self):
        self.assertEqual(correct.run.__defaults__[-1], "primary")


if __name__ == "__main__":
    unittest.main()
