import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_aperture as ap


class ApertureSweepTests(unittest.TestCase):
    def test_equal_height(self):
        x,y = ap.equal_height(24),ap.equal_height(48)
        self.assertAlmostEqual(x["degrees"],y["degrees"],places=4)
        self.assertTrue(44 < y["degrees"] < 45)
        self.assertGreater(abs(y["even_q"]-y["odd_q"]), .001)
        self.assertLess(y["mismatch"], 1e-10)

    def test_native_moments_and_gate(self):
        from bressloff_exchange import coefficients
        data = ap.report()["rows"]
        for row in data:
            if row["angular_degeneracy"] or row["global_linear_peak"]["parity"] != "even":
                self.assertIsNone(row["nonlinear_check"])
        peak = data[-2]["global_linear_peak"]
        native = coefficients("even", 48, q=peak["q"])
        self.assertAlmostEqual(peak["gamma0"], native["self_constant"], places=11)
        self.assertAlmostEqual(peak["cubic_gap"], native["gap_constant"], places=11)
        self.assertAlmostEqual(2*peak["triad_coefficient"], native["eta_per_bias"], places=11)

    def test_pure_cosine(self):
        mode = np.cos(2*np.pi*np.arange(48)/48)/np.sqrt(24)
        row = ap._moments(mode, "even")
        self.assertAlmostEqual(row["gamma0"], 1.5)
        self.assertAlmostEqual(row["cubic_gap"], 0.)
        self.assertAlmostEqual(row["square_gap"], 1.5)

    def test_requested_angles_and_report_shape(self):
        data = ap.report()
        self.assertEqual(data["aperture_half_width_degrees"], [0, 5, 15, 30, 45, 60, 90])
        self.assertEqual(len(data["rows"]), 7)
        self.assertTrue(all("even" in r["parity_branches"] and "odd" in r["parity_branches"] for r in data["rows"]))

    def test_finite_native_symbol_crosscheck_at_60(self):
        check = ap.native_crosscheck(60)
        self.assertLess(check["max_abs"], 1e-12)

    def test_both_parity_maxima_are_not_assumed_even(self):
        for row in ap.report()["rows"]:
            self.assertIn("global_linear_peak", row)
            self.assertTrue(np.isfinite(row["global_linear_peak"]["gain"]))
            for branch in row["parity_branches"].values():
                self.assertIn("maxima", branch)
                self.assertTrue(branch["maxima"])
                self.assertTrue(all(np.isfinite(x["gain"]) for x in branch["maxima"]))

    def test_ninety_is_degenerate_and_has_no_selection(self):
        row = ap.report()["rows"][-1]
        self.assertTrue(row["angular_degeneracy"])
        self.assertIsNone(row["selection_prediction"])

    def test_cli_writes_reproducible_json(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "aperture.json"
            ap.main(["--out", str(out)])
            saved = json.loads(out.read_text())
        self.assertEqual(saved["format"], "bressloff-aperture-v1")
        self.assertEqual(len(saved["rows"]), 7)


if __name__ == "__main__":
    unittest.main()
