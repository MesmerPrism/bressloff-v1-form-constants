import argparse
import json
import tempfile
import unittest
from pathlib import Path

from bressloff_translation_alignment import (EXPECTED_INPUT_LF_SHA256, align_case,
                                              largest_symmetric_2x2, make_report)


BASE = dict(old_defect=2e-15, old_block=[[2e-13, 3e-15], [1e-15, 4e-13]],
            alpha=1e-3, rank_E=3e-15, cross=2e-15, rank_d=4e-17,
            old_l1=0.1, g4=4e-3, original_g=1e-3, original_ritz=1.2e-3)
ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "translation21": ROOT / "reports/bressloff-translation-weighted.json",
    "translation27": ROOT / "reports/bressloff-translation-27.json",
    "translation33": ROOT / "reports/bressloff-translation-33.json",
    "rank": ROOT / "reports/bressloff-translation-rank.json",
    "relative": ROOT / "reports/bressloff-translation-relative.json",
}


class AlignmentTests(unittest.TestCase):
    def test_old_block_drives_lambda_and_factor_two_projector_bound(self):
        result = align_case(**BASE, budget=5e-12)
        lam = largest_symmetric_2x2(BASE["old_block"])
        eta = result["eta"]
        self.assertLess(abs(result["lambda_max_old_A0"] - lam), 1e-22)
        self.assertLess(abs(result["d_projector_change_bound"] - 2 * (BASE["old_l1"] + 5e-12) * eta), 1e-22)
        self.assertNotEqual(result["lambda_max_old_A0"], BASE["alpha"])

    def test_budget_is_input_and_varies_bounds(self):
        tight = align_case(**BASE, budget=5e-14)
        loose = align_case(**BASE, budget=5e-12)
        self.assertGreater(loose["e0_input"], tight["e0_input"])
        self.assertGreater(loose["r_input"], tight["r_input"])
        self.assertGreater(loose["d_prime"], tight["d_prime"])
        self.assertTrue(tight["budget_pass"])
        self.assertTrue(loose["budget_pass"])

    def test_rejects_bad_controls_and_large_budget(self):
        with self.assertRaises(ValueError):
            align_case(**{**BASE, "old_block": [[1]]}, budget=5e-12)
        rejected = align_case(**BASE, budget=5e-10)
        self.assertFalse(rejected["budget_pass"])
        self.assertFalse(rejected["d_ceiling_ok"])

    def test_nonpositive_denominator_is_not_claimed(self):
        with self.assertRaises(ValueError):
            align_case(**{**BASE, "alpha": 1e-13}, budget=5e-12)

    def test_true_report_replay_accepts_lf_and_crlf(self):
        for line_ending in (b"\n", b"\r\n"):
            with self.subTest(line_ending=line_ending):
                with tempfile.TemporaryDirectory() as name:
                    directory = Path(name)
                    copied = {}
                    for role, source in INPUTS.items():
                        target = directory / source.name
                        data = source.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                        target.write_bytes(data.replace(b"\n", line_ending))
                        copied[role] = target
                    args = argparse.Namespace(
                        translations={21: str(copied["translation21"]), 27: str(copied["translation27"]), 33: str(copied["translation33"])},
                        rank_report=str(copied["rank"]), relative_report=str(copied["relative"]),
                    )
                    result = make_report(args)
                    self.assertEqual(len(result["rows"]), 3)
                    self.assertEqual(result["source_controls"]["expected_input_lf_normalized_sha256"], EXPECTED_INPUT_LF_SHA256)

    def test_changed_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            changed = directory / INPUTS["translation21"].name
            changed.write_bytes(INPUTS["translation21"].read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "digest disagreement"):
                from bressloff_translation_alignment import validate_translation
                validate_translation(changed, 21, "translation21")


if __name__ == "__main__":
    unittest.main()
