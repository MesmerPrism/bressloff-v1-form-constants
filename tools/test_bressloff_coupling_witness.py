import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_coupling_witness as witness


class CouplingWitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.report_path = cls.root / "reports" / "bressloff-coupling-witness.json"
        cls.data = json.loads(cls.report_path.read_text())

    def test_metadata_and_two_hash_checked_rows(self):
        self.assertEqual(self.data["format"], witness.FORMAT)
        self.assertFalse(self.data["calibration_claim_allowed"])
        self.assertEqual(len(self.data["rows"]), 2)
        self.assertIn("cross-checked", self.data["hash_checks"])
        self.assertEqual({r["n"] for r in self.data["rows"]}, set(witness.FIELDS))

    def test_lower_bound_beats_low_upper_for_both_gap_assumptions(self):
        for row in self.data["rows"]:
            self.assertGreater(row["coupling_lower_bound"], 0.13)
            self.assertGreater(row["low_witness"]["low_margin_upper_bound"], 0.2)
            self.assertGreater(row["finite_rule_penalty_lower_bound"], row["low_witness"]["low_margin_upper_bound"])
            self.assertGreater(row["uniform_tail_penalty_lower_bound"], row["low_witness"]["low_margin_upper_bound"])
            self.assertTrue(row["finite_rule_lower_penalty_exceeds_low_upper"])
            self.assertTrue(row["uniform_lower_penalty_exceeds_low_upper"])

    def test_wrap_and_slope_checks_are_recorded(self):
        for row in self.data["rows"]:
            self.assertLess(row["direct_modulation_max_error"], 1e-10)
            self.assertEqual(row["plane_wave"]["retained_index"], [99, 99])
            self.assertEqual(row["plane_wave"]["angular_channel"], "single channel")
            self.assertGreater(row["slope_range"][0], 0)
            self.assertGreaterEqual(row["low_witness"]["lateral_symbol_min"], -1e-14)

    def test_direct_modulation_helper_on_small_periodic_array(self):
        rng = np.random.default_rng(7)
        inverse = 1.0 + rng.random((9, 9))
        self.assertLess(witness.direct_modulation_check(inverse, 9, 3, 3), 1e-12)

    def test_report_can_be_serialized_to_temp_output(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "coupling.json"
            out.write_text(json.dumps(self.data, indent=2) + "\n")
            self.assertEqual(json.loads(out.read_text())["format"], witness.FORMAT)


if __name__ == "__main__":
    unittest.main()
