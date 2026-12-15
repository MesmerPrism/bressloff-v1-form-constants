import json
import unittest

from regenerate import ROOT, check


class ReferenceChecks(unittest.TestCase):
    def test_require_complete_stability_comparisons(self):
        key = "paper-calibration"
        data = json.loads((ROOT / "reports/paper-calibration.json").read_bytes())
        check(key, data)
        for row in data["runs"] + data["stability_reports"]:
            comparison = (row.get("curve_metrics") or {}).get("source_comparison")
            if not comparison:
                continue
            series = comparison.pop("series")
            with self.assertRaises(ValueError):
                check(key, data)
            comparison["series"] = series

    def test_reject_duplicate_geometry_profiles(self):
        key = "figure-targets/bressloff-generated-stills"
        data = json.loads((ROOT / "reports" / (key + ".json")).read_bytes())
        check(key, data)
        data["stills"][1] = data["stills"][0]
        with self.assertRaises(ValueError):
            check(key, data)
