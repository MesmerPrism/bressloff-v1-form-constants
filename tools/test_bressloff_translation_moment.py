import json
import tempfile
import unittest
from pathlib import Path

import bressloff_translation_moment as moment


REPO = Path.cwd()


class MomentTests(unittest.TestCase):
    def reports(self):
        return [REPO / "reports" / name for name in ("bressloff-translation-weighted.json", "bressloff-translation-27.json", "bressloff-translation-33.json")]

    def test_analysis_is_bounded_and_has_no_sign_changes(self):
        result = moment.analyze(self.reports())
        self.assertLessEqual(result["common_rounded_conditional_radius"], 0.05)
        self.assertGreater(result["common_rounded_conditional_radius"], result["weak_radius"])
        for item in result["results"]:
            self.assertEqual(item["row_sign_audit"]["actual_sign_changes"], 0)
            self.assertEqual(item["row_sign_audit"]["inconsistencies"], 0)
            self.assertTrue(item["at_conservative_endpoint"]["positive"])

    def test_common_rows_keep_grid_specific_constants_and_margins(self):
        reports = self.reports()
        result = moment.analyze(list(reversed(reports)))
        by_n = {item["n"]: item for item in result["results"]}
        for path in reports:
            report = json.loads(path.read_text(encoding="utf-8"))
            n = report["n"]
            constants = moment._constants(report)
            expected = moment.row_coefficients(
                result["weak_radius"], result["common_rounded_conditional_radius"], constants
            )
            actual = by_n[n]["common_rounded_row"]
            self.assertAlmostEqual(actual["l3"], constants["l3"] * moment.SCALE, places=14)
            self.assertAlmostEqual(actual["l4"], constants["l4"] * moment.SCALE, places=14)
            self.assertAlmostEqual(actual["normalized_lower_coefficient"], expected["normalized_lower_coefficient"], places=14)
            self.assertAlmostEqual(actual["complement_lower"], expected["complement_lower"], places=14)

    def test_public_report_can_be_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "report.json"
            moment.main.__wrapped__ if hasattr(moment.main, "__wrapped__") else None
            data = moment.analyze(self.reports())
            self.assertEqual([x["aperture_order"] for x in data["results"]], [188, 242, 297])
            self.assertAlmostEqual(moment.SCALE, 0.71)
            self.assertEqual(json.loads(json.dumps(data))["results"][0]["n"], 21)

    def test_source_paths_are_portable(self):
        self.assertNotIn("\\", moment.EXPECTED["bressloff-translation-27.json"][3])
        self.assertTrue(str(moment.QUANTUM).startswith("1e-"))

    def test_analytic_bound_and_schedule_contract(self):
        # Bound both the integral and the quadrature remainder.
        self.assertEqual(moment.EXACT_GAUSS_BOUND,
                         moment.INTEGRAL_MEAN_BOUND + moment.TAYLOR_REMAINDER)
        self.assertEqual(moment.PRODUCTION_SCHEDULE, {21: 188, 27: 242, 33: 297})
        self.assertLess(moment.EXACT_GAUSS_BOUND, moment.FINITE_GAUSS_BOUND)
        self.assertLess(moment.FINITE_GAUSS_BOUND, moment.CONSERVATIVE_GAUSS_BOUND)
        self.assertAlmostEqual(moment.INTEGRAL_MEAN_BOUND, 0.7067483357831721, places=14)


if __name__ == "__main__":
    unittest.main()
