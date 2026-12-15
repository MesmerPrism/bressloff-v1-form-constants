import json
import unittest
from pathlib import Path


class EndpointReportTests(unittest.TestCase):
    def test_equal_gain_reference_uses_actual_wider_field(self):
        from bressloff_odd_endpoint import cutoff_summaries
        path = Path(__file__).parents[1] / "reports" / "bressloff-odd-endpoint.json"
        data = json.loads(path.read_bytes())["different_cutoff_comparisons"]
        self.assertEqual(data, cutoff_summaries())
        self.assertEqual(data["wider_corrected_summary_at_0.10"]["n"],279)
        self.assertEqual(data["wider_corrected_summary_at_0.10"]["field"]["excess"],0.10)

    def test_report_schema_when_generated(self):
        path = Path(__file__).parents[1] / "reports" / "bressloff-odd-endpoint.json"
        if not path.exists(): self.skipTest("numerical report not generated")
        data = json.loads(path.read_text())
        self.assertEqual(data["format"], "bressloff-odd-endpoint-v1")
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(data["target_excess"], .1)
        self.assertIn("rows_n25", data)
        self.assertIn("dealiased_fixed_steps", data)
        self.assertIn("n39_dealiased_check", data)
        for row in data["rows_n25"]:
            self.assertIn("residual_p5n", row)
            self.assertIn("invariant_product_phase_unwrapped", row)


if __name__ == "__main__": unittest.main()
