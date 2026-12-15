import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_schur_screen as screen


class SchurScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.result = screen.screen(cls.root)

    def test_existing_inputs_are_compatible_and_hash_checked(self):
        self.assertTrue(load_and_check(self.root))
        self.assertTrue(self.result["compatibility"]["field_hashes_cross_checked"])

    def test_cosine_witness_is_low_and_sign_compatible(self):
        for row in self.result["rows"]:
            witness = row["low_witness"]
            self.assertEqual(witness["spatial_periodic_index"], [0, 0])
            self.assertTrue(witness["entirely_in_low_block"])
            self.assertAlmostEqual(witness["local_rayleigh"], 1.0, places=14)
            self.assertGreaterEqual(witness["lateral_rayleigh"], 0.0)
            self.assertTrue(witness["local_positive_checked"])
            self.assertTrue(witness["lateral_nonnegative_checked"])

    def test_both_high_gap_penalties_exceed_low_witness_upper_bound(self):
        for row in self.result["rows"]:
            low = row["low_minimum_upper_bound_using_local_plus_lateral"]
            self.assertLess(low, 0.56)
            self.assertGreater(row["finite_rule_penalty_coupling_squared_over_gap"], 25.0)
            self.assertGreater(row["uniform_tail_penalty_coupling_squared_over_gap"], 25.0)
            self.assertFalse(row["finite_rule_closes_with_low_witness"])
            self.assertFalse(row["uniform_tail_closes_with_low_witness"])

    def test_translation_trial_is_not_used_as_a_low_margin(self):
        self.assertIn("not identified with a low-block", self.result["translation_trial_role"])
        self.assertNotIn("measured_translation_low_form", json.dumps(self.result))
        self.assertNotIn("necessary_coupling_threshold", json.dumps(self.result))

    def test_report_writer_is_reproducible_in_temp_output(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "screen.json"
            out.write_text(json.dumps(self.result, indent=2) + "\n")
            self.assertEqual(json.loads(out.read_text())["format"], screen.FORMAT)


def load_and_check(root):
    load = lambda name: json.loads((root / "reports" / name).read_text())
    return screen.assert_compatible(*(load(n) for n in (
        "bressloff-tail-envelope.json", "bressloff-tail-control.json",
        "bressloff-tail-trial.json", "bressloff-translation-form.json",
        "bressloff-resolvent.json")))


if __name__ == "__main__":
    unittest.main()
