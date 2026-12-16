import importlib.util
import unittest
from pathlib import Path


MODULE = Path(__file__).with_name("bressloff_positive_odd_high.py")
spec = importlib.util.spec_from_file_location("positive_odd_high", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class HighOddTests(unittest.TestCase):
    def test_targets_are_small_steps_from_checked_six_percent(self):
        self.assertEqual(module.TARGET_GAINS, [0.06, 0.07, 0.08, 0.09, 0.10])
        self.assertTrue(all((b - a) <= 0.01 + 1e-15 for a, b in zip(module.TARGET_GAINS, module.TARGET_GAINS[1:])))

    def test_anchor_permutation_is_derived_from_rates_and_exchange(self):
        permutation = module.derive_anchor_permutation(
            [-0.008423856920840356, -0.005796185810672316],
            [-0.005796185810672316, -0.008423856920840356],
            [0.9994472380125058, -0.9998327259419062],
            [-0.9998327259419062, 0.9994472380125058],
        )
        self.assertEqual(permutation, [1, 0])

    def test_failed_candidate_records_both_stationary_controls(self):
        record = module.failure_record(0.09, {"3": {"stationary_residual": 8.85e-14}, "5": {"stationary_residual": 5.07e-12}})
        self.assertEqual(record["gain"], 0.09)
        self.assertEqual(record["controls"]["3"]["stationary_residual"], 8.85e-14)
        self.assertEqual(record["controls"]["5"]["stationary_residual"], 5.07e-12)


    def test_report_paths_are_relative_and_outputs_are_scoped(self):
        self.assertFalse(Path(module.DEFAULT_OUT).is_absolute())
        self.assertEqual(module.DEFAULT_WORK_DIR, "Figure38-123/positive_odd_high")
        self.assertEqual(module.DEFAULT_OUT, "reports/bressloff-positive-odd-high.json")


    def test_guard_rejects_missing_or_failed_residuals(self):
        pair = dict(stationary_residual=1e-13, independent_residual=1e-13)
        self.assertTrue(module.accepted_controls({"3": pair, "5": pair}))
        self.assertFalse(module.accepted_controls({"3": pair}))
        for key in pair:
            for bad in (-1, float("nan"), 2e-12):
                self.assertFalse(module.accepted_controls({"3": pair, "5": dict(pair, **{key: bad})}))

    def test_anchor_rejects_unmatched_rates_despite_correct_exchange(self):
        with self.assertRaises(ArithmeticError):
            module.derive_anchor_permutation([-0.01, -0.02], [-0.01, -0.03], [1, -1], [1, -1])


if __name__ == "__main__":
    unittest.main()
