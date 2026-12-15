import json
import unittest

from temporal_observations import CODES, ROOT, aggregate, ratings, report


def fixture():
    return [dict(pcode=person, condition=code, geometric=3, detail=4 if code == "3" else 2)
            for person in ("one", "two", "three") for code in CODES]


class ObservationTests(unittest.TestCase):
    def test_tied_peaks_share_probability_and_exclude_sine(self):
        x = fixture()
        for r in x:
            if r["condition"] == "A":
                r["geometric"] = 5
        out = aggregate(x, 65)["geometric"]
        self.assertEqual(out["group_peak_bootstrap"]["fractional_mass"], [.125]*8)
        self.assertEqual(out["group_peak_bootstrap"]["tie_fraction"], 1.)
        self.assertEqual(out["individual_peaks"]["sole_count"], [0]*8)
        self.assertEqual(out["individual_peaks"]["including_ties_count"], [3]*8)
        self.assertEqual(out["waveform_11_square_minus_sine"]["mean"], -2.)

    def test_paired_resampling_keeps_constant_difference(self):
        x = fixture()
        for r in x:
            if r["pcode"] == "one":
                r["detail"] += 1
            if r["pcode"] == "two":
                r["detail"] -= 1
        out = aggregate(x, 100)["detail"]
        self.assertEqual(out["group_peak_bootstrap"]["fractional_mass"][3], 1.)
        self.assertEqual(out["waveform_11_square_minus_sine"]["paired_ci95"], [2., 2.])
        self.assertEqual(out["individual_peaks"]["people_with_tie"], 0)

    def test_reject_incomplete_duplicate_and_invalid_values(self):
        x = fixture()
        for bad in (x[:-1], x+[x[0]], x[:-1]+[dict(x[-1], condition="X")],
                    x[:-1]+[dict(x[-1], detail="nan")], x[:-1]+[dict(x[-1], geometric=6)]):
            with self.assertRaises(ValueError):
                ratings(bad)

    def test_summary_has_no_individual_rows(self):
        data = (ROOT/"reports/temporal-observations.json").read_text()
        self.assertNotIn("pcode", data)
        out = json.loads(data)
        self.assertFalse(out["calibration_claim_allowed"])
        for label, sample in out["samples"].items():
            for entry in sample["metrics"].values():
                n = 51 if label == "included" else 55
                self.assertEqual(entry["n"], n)
                self.assertAlmostEqual(sum(entry["group_peak_bootstrap"]["fractional_mass"]), 1.)
                paired = entry["waveform_11_square_minus_sine"]
                self.assertEqual(sum(paired[k] for k in ("positive", "negative", "tied")), n)
                peaks = entry["individual_peaks"]
                self.assertEqual(sum(peaks["sole_count"])+peaks["people_with_tie"], n)

    @unittest.skipUnless(all((ROOT/"private/empirical"/f"df_vhq_lab_dims{s}.csv").is_file()
                             for s in ("", "_excluded")), "Optional study files unavailable")
    def test_regeneration(self):
        expected = json.loads((ROOT/"reports/temporal-observations.json").read_bytes())
        actual = report(ROOT/"private/empirical")
        self.assertEqual(json.loads(json.dumps(actual)), expected)
