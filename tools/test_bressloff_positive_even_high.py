import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("positive_even_high", HERE / "bressloff_positive_even_high.py")
subject = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)


class PositiveEvenHighTests(unittest.TestCase):
    def test_hash_and_pause_guards(self):
        self.assertTrue(subject.accepted_hash("abc", "abc"))
        with self.assertRaises(ValueError):
            subject.accepted_hash("abc", "def")
        with tempfile.TemporaryDirectory() as work:
            marker = Path(work) / "PAUSE"
            self.assertFalse(subject.pause_present([marker]))
            marker.touch()
            self.assertTrue(subject.pause_present([marker]))

    def test_five_point_coefficients_are_consistent(self):
        self.assertEqual(subject.FIVE_POINT_COEFFICIENTS, (1, -8, 0, 8, -1))
        self.assertAlmostEqual(sum(subject.FIVE_POINT_COEFFICIENTS), 0)

    def test_overlap_tracking_is_phase_invariant(self):
        previous = [np.array([1., 0.]), np.array([0., 1.])]
        current = [np.array([0., -1.]), np.array([-1., 0.])]
        result = subject.match_two_modes(previous, current)
        self.assertEqual(result["permutation"], [1, 0])
        self.assertTrue(all(value > .99 for value in result["overlaps"]))

    def test_threshold_failures_are_explicit(self):
        checks = subject.threshold_failures({"five_n_stationary": 2e-12, "five_n_independent": 3e-13,
                                             "seven_n_stationary": 3e-13, "seven_n_independent": 3e-13,
                                             "full_jacobian_7n": 2e-10, "independent_jacobian_7n": 3e-13},
                                            1e-12, 1e-10)
        self.assertIn("five_n_stationary", checks)
        self.assertIn("full_jacobian_7n", checks)
        self.assertNotIn("seven_n_stationary", checks)

    def test_positive_growth_can_slow_and_still_persist(self):
        rows = [{"tracked_rates": [v, -.01], "accepted_controls": True} for v in (.0035, .0034, .0033)]
        links = [{"ambiguous": [False, True]}] * 2
        report = subject.make_report(rows, links, {}, "")
        self.assertTrue(report["key_finding"]["growth_persists_on_samples"])
        self.assertFalse(report["key_finding"]["growth_rate_increases_end_to_end"])
        rows[1]["accepted_controls"] = False
        self.assertFalse(subject.make_report(rows, links, {}, "")["key_finding"]["growth_persists_on_samples"])

    def test_report_has_false_claim_flags(self):
        report = subject.make_report([], [], {}, [])
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertFalse(report["stability_claim_allowed"])
        self.assertIn("reproducible_cli", report)


if __name__ == "__main__":
    unittest.main()
