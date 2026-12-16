import json
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
import bressloff_translation_inner as inner


BASE = HERE.parent
REPORT_DIR = pathlib.Path.cwd() / "reports"
if not (REPORT_DIR / "bressloff-translation-parity.json").exists():
    REPORT_DIR = BASE / "reports"
PARITY = REPORT_DIR / "bressloff-translation-parity.json"
WEIGHTED = REPORT_DIR / "bressloff-translation-weighted.json"


class InnerTranslationTests(unittest.TestCase):
    def test_replays_stored_weighted_rows_and_old_coefficients(self):
        result = inner.analyze(PARITY, WEIGHTED, pause=BASE / "NO_PAUSE")
        row = result["grid_results"]["n21_weighted"]["replay"][0]
        self.assertAlmostEqual(row["computed_new"], 0.0034935976950063426, places=15)
        self.assertAlmostEqual(row["computed_old"], 0.0034913273320916305, places=15)

    def test_integrity_rejects_changed_claim_metadata(self):
        data = json.loads(WEIGHTED.read_text())
        data["stability_claim_allowed"] = True
        with self.assertRaises(ValueError):
            inner.validate_inputs(json.loads(PARITY.read_text()), data)

    def test_rounded_endpoint_keeps_both_coefficients_positive(self):
        result = inner.analyze(PARITY, WEIGHTED, pause=BASE / "NO_PAUSE")
        endpoint = result["common_endpoint"]
        row = result["grid_results"]["n21_weighted"]["shared_row"]
        self.assertGreater(row["old_coefficient"], 0.0)
        self.assertGreater(row["new_coefficient"], 0.0)
        self.assertEqual(round(endpoint * 1_000_000), endpoint * 1_000_000)

    def test_replays_24_rows_on_each_grid(self):
        result = inner.analyze(PARITY, WEIGHTED, pause=BASE / "NO_PAUSE")
        self.assertEqual(result["grid_results"]["n15_parity"]["replayed_rows"], 24)
        self.assertEqual(result["grid_results"]["n21_weighted"]["replayed_rows"], 24)

    def test_tampered_parity_row_is_rejected(self):
        parity = json.loads(PARITY.read_text())
        parity["parity"]["parity_formula_annuli"][0]["normalized_lower_coefficient"] += 1e-4
        with self.assertRaises(ValueError):
            inner.analyze_dicts(parity, json.loads(WEIGHTED.read_text()), pause=BASE / "NO_PAUSE")

    def test_pinned_hashes_and_strict_flags(self):
        parity, weighted = json.loads(PARITY.read_text()), json.loads(WEIGHTED.read_text())
        self.assertEqual(parity["input"]["sha256"], inner.PARITY_FIELD_SHA256)
        self.assertEqual(weighted["input"]["sha256"], inner.WEIGHTED_FIELD_SHA256)
        inner.validate_inputs(parity, weighted)

    def test_weighted_success_uses_new_when_old_is_negative(self):
        weighted = json.loads(WEIGHTED.read_text())
        c = inner.constants(weighted)
        row = inner.row_from_constants(c, 0.007317547896648625, 0.008493951406240598)
        self.assertLess(row["old_coefficient"], 0.0)
        self.assertGreater(row["new_coefficient"], 0.0)
        self.assertTrue(inner.weighted_new_row(c, row["a"], row["b"])["positive"])

    def test_tampered_linkage_is_rejected(self):
        parity, weighted = json.loads(PARITY.read_text()), json.loads(WEIGHTED.read_text())
        weighted["control"]["geometric_grid_rows"][1]["b"] += 1e-9
        with self.assertRaises(ValueError):
            inner.analyze_dicts(parity, weighted, pause=BASE / "NO_PAUSE")


if __name__ == "__main__":
    unittest.main()
