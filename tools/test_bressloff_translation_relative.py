import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bressloff_translation_relative import coefficient, exact_conversion, measurement_gate, normalized_sha256, validate_rank_report


CONSTANTS = {
    "projected": -1e-13, "linear_norm": 1e-16, "k": 0.004,
    "e0": 1e-15, "e1": 1e-14, "w": 1.8, "tau": 1e-20,
    "l1": 0.09, "l2": 1.7, "l3": 14.0, "l4": 110.0,
    "t3": 1e-16, "e2": 0.1, "e3": 0.2, "weighted_e2": 0.27,
}
CONVERSION = {"g": 0.001, "g4": 0.004, "g3_exact": 0.001}


class RelativeArithmeticTests(unittest.TestCase):
    def test_complement_gap_includes_two_mode_residual_exactly_once(self):
        spectrum = [0., 0., 0.003, 0.006]
        g3 = spectrum[2] - 1e-10 - 5e-12
        row = {"e0": 2e-9, "g": g3 - 2e-9}
        source = {"control": {"annulus_rows": [row], "evidence": {"lift_norm_upper": 0.0}}}
        schur = {"sectors": {"zero": {"estimated_error": 0., "complementary_block": {"coercivity": 1.}}}}
        result = exact_conversion(21, source, schur, spectrum)
        self.assertEqual(result["g"], row["g"])
        self.assertEqual(result["g3_exact"], g3)
        row["g"] = g3
        with self.assertRaises(ValueError):
            exact_conversion(21, source, schur, spectrum)

    def test_a_less_than_b_still_includes_nonzero_d(self):
        row = coefficient(CONSTANTS, CONVERSION, 0.0105, 0.015, 1e-8, 1e-8, 1.0)
        direct = CONSTANTS["l1"] / math.sqrt((CONVERSION["g"] - 1e-8) * (CONVERSION["g4"] - 2e-8))
        self.assertAlmostEqual(row["relative_first"], direct + 1e-8 / (CONVERSION["g"] - 1e-8))

    def test_a_equal_b_includes_d_term(self):
        row = coefficient(CONSTANTS, CONVERSION, 0.015, 0.015, 1e-8, 1e-8, 1.0)
        direct = CONSTANTS["l1"] / math.sqrt((CONVERSION["g"] - 1e-8) * (CONVERSION["g4"] - 2e-8))
        self.assertAlmostEqual(row["relative_first"], direct + 1e-8 / (CONVERSION["g"] - 1e-8))

    def test_moment_scale_hits_all_taylor_terms(self):
        ordinary = coefficient(CONSTANTS, CONVERSION, 0.0105, 0.015, 1e-8, 1e-8, 1.0)
        moment = coefficient(CONSTANTS, CONVERSION, 0.0105, 0.015, 1e-8, 1e-8, 0.71)
        self.assertLess(moment["trial_loss"], ordinary["trial_loss"])
        self.assertLess(moment["rho"], ordinary["rho"])

    def test_invalid_gap_rejected(self):
        with self.assertRaises(ValueError):
            coefficient(CONSTANTS, {"g": 1e-8, "g4": 2e-8}, 0.0105, 0.015, 1e-8, 1e-8, 1.0)

    def test_measurement_gate_missing_and_invalid(self):
        missing = measurement_gate(CONVERSION, 1e-8, None, None, None, 1e-10, 1e-10)
        self.assertFalse(missing["accepted"])
        invalid = measurement_gate(CONVERSION, 1e-8, -1.0, 0.0, 0.0, 1e-10, 1e-10)
        self.assertEqual(invalid["status"], "invalid_rank_three_measurements")

    def test_measurement_gate_rejects_bad_ritz(self):
        rejected = measurement_gate(CONVERSION, 1e-8, 0.004, 0.0, 0.0, 1e-10, 1e-10)
        self.assertFalse(rejected["accepted"])

    def test_crlf_and_lf_have_same_normalized_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            lf = Path(directory) / "lf.json"
            crlf = Path(directory) / "crlf.json"
            lf.write_bytes(b'{"x": 1}\n{"y": 2}\n')
            crlf.write_bytes(b'{"x": 1}\r\n{"y": 2}\r\n')
            self.assertEqual(normalized_sha256(lf), normalized_sha256(crlf))

    def test_missing_corrupt_and_swapped_rank_inputs_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.json"
            with self.assertRaises(ValueError):
                validate_rank_report(missing, {21: Path("n21.json"), 27: Path("n27.json"), 33: Path("n33.json")})
            with patch("bressloff_translation_relative.verify_input"), patch("bressloff_translation_relative.json_report", return_value={}):
                with self.assertRaises(ValueError):
                    validate_rank_report(Path(directory) / "corrupt.json", {21: Path("n21.json"), 27: Path("n27.json"), 33: Path("n33.json")})
            swapped = {"format": "bressloff-translation-rank-three-125-v3",
                       "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
                       "production_eigensolve_run": True, "generalized_eigensolve": False,
                       "status": "complete", "cases": [{"n": 27, "ordinal": 1}]}
            with patch("bressloff_translation_relative.verify_input"), patch("bressloff_translation_relative.json_report", return_value=swapped):
                with self.assertRaises(ValueError):
                    validate_rank_report(Path(directory) / "swapped.json", {21: Path("n21.json"), 27: Path("n27.json"), 33: Path("n33.json")})


if __name__ == "__main__":
    unittest.main()
