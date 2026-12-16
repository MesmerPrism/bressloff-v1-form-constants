import unittest
from pathlib import Path
from unittest.mock import patch

import bressloff_spatial_step_459 as step


class SpatialStep459Tests(unittest.TestCase):
    def test_contract_constants_are_459_and_wider_aperture(self):
        self.assertEqual(step.N, 459)
        self.assertEqual(step.M, 96)
        self.assertEqual(step.P, 1377)
        self.assertEqual(step.ORDER, 4349)
        self.assertEqual(step.Q, 1.0036017573926368)
        self.assertEqual(step.MU, 0.9953930048807454)
        self.assertEqual(step.BIAS, 0.01)

    def test_unknown_inputs_fail_without_external_arrays(self):
        with self.assertRaises(ValueError):
            step.input_for(458, "first")
        with self.assertRaises(ValueError):
            step.input_for(459, "other", Path("."))

    def test_schema_keys_match_spatial_step(self):
        self.assertEqual(step.ROW_KEYS, ("n", "m", "field_sha256", "vector_sha256", "vector",
                                         "rate", "residual", "field", "radius", "transfer"))

    def test_459_field_guard_rejects_missing_data(self):
        with self.assertRaises(FileNotFoundError):
            step._field(Path("."))

    def test_field_shift_may_be_omitted_but_null_or_nonzero_is_rejected(self):
        record = {"n": step.N, "m": step.M, "p": step.P, "q": step.Q,
                  "mu": step.MU, "bias": step.BIAS, "aperture_nodes": step.ORDER}
        step._check_common(record, "field", shift=(0.0, 0.0), allow_shift_omission=True)
        for value in (None, [1.0, 0.0]):
            bad = dict(record, shift=value)
            with self.assertRaises(ValueError):
                step._check_common(bad, "field", shift=(0.0, 0.0), allow_shift_omission=True)
        with self.assertRaises(ValueError):
            step._check_common(record, "mode")

    def test_prior_guard_uses_reports_without_external_arrays(self):
        old, rows = step._guard_previous(Path(__file__).resolve().parents[1])
        self.assertEqual(old["format"], "bressloff-spatial-step-v1")
        self.assertEqual(set(rows), {"first", "neighbor"})
        self.assertEqual(rows["first"]["n"], 423)
        self.assertEqual(rows["neighbor"]["transfer"]["n"], 423)

    def test_previous_guard_rejects_changed_report(self):
        with patch.object(step, "_repo_report", side_effect=lambda name: {"q": 0} if name == "bressloff-spatial-step.json" else {}):
            with self.assertRaises(ValueError):
                step._guard_previous(Path("."))


if __name__ == "__main__":
    unittest.main()
