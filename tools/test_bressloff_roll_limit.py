import json
from pathlib import Path
import unittest

from bressloff_exchange import Roll
from bressloff_roll_limit import Sheet
import numpy as np


class LimitTest(unittest.TestCase):
    def test_overlap_with_roll_report(self):
        baseline = Roll("even", 33, 24).evaluate(.01, .01)
        s = Sheet(33, 24)
        z = s.stationary(.01)
        row = s.measure(z, .01)
        for key in ("amplitude", "transverse_rate", "paired_rate", "translation_rate"):
            self.assertAlmostEqual(row[key], baseline[key], delta=2e-10)
        self.assertAlmostEqual(row["axial_rate"], baseline["other_rate"], delta=2e-10)
        self.assertLess(row["residual"], 1e-12)
        self.assertGreater(row["positive_share"], .5)

    def test_loss_of_additional_sector(self):
        s = Sheet(41, 24)
        z = s.stationary(.01)
        before = s.measure(z, .01)
        w = s.stationary(.012, z)
        after = s.measure(w, .012)
        self.assertLess(before["axial_rate"], 0.)
        self.assertGreater(after["axial_rate"], 0.)
        for row in (before, after):
            self.assertGreater(row["transverse_rate"], 0.)
            self.assertLess(abs(row["translation_rate"]), 1.e-10)

    def test_opposite_grid_phases(self):
        rows = []
        for sign in (-1, 1):
            s = Sheet(41, 24, sign)
            z = s.stationary(.01)
            rows.append(s.measure(z, .01))
        for key in ("amplitude", "transverse_rate", "paired_rate"):
            self.assertAlmostEqual(rows[0][key], rows[1][key], delta=1e-10)

    def test_axial_crossing_mode_is_not_translation(self):
        s = Sheet(41, 24)
        z = s.stationary(.012)
        rates, vectors, _ = s.spectrum(z, .012, 0, 1, axial_odd=True)
        self.assertGreater(rates[0], 0.)
        v = vectors[0]
        np.testing.assert_allclose(v, -v[:, (-np.arange(s.m)) % s.m], atol=1e-10)
        np.testing.assert_allclose(v, -v[(-np.arange(s.n)) % s.n], atol=1e-10)

    def test_half_bin_effect_is_gain_dependent(self):
        signs = []
        for offset in (0., .5):
            s = Sheet(21, 24, offset=offset)
            z = None
            for e in (.01, .02, .04, .06, .08, .1, .12, .15, .2, .3, .5, .75, 1., 1.5, 2., 3., 4.):
                z = s.stationary(e, z)
                if e == .01:
                    self.assertGreater(s.measure(z, e)["transverse_rate"], 0.)
            signs.append(s.measure(z, 4.)["transverse_rate"])
        self.assertGreater(signs[0], 0.)
        self.assertLess(signs[1], 0.)

    def test_exact_complex_block(self):
        # Check the FFT operator against a dense spatial representation.
        s = Sheet(11, 24, offset=.5)
        e, j = .01, 1
        z = s.stationary(e)
        slope = (1.-np.tanh(z)**2)/(1.-.01*np.tanh(z))**2
        scale = np.sqrt(slope.ravel())
        mat = np.kron(np.eye(s.n), s.local).astype(complex)
        transform = np.fft.fft(np.eye(s.n), norm="ortho")
        for i, d in enumerate(s.block(j).T):
            mat[i::s.m, i::s.m] += transform.conj().T@(d[:, None]*transform)
        dense = s.mu*(1+e)*np.linalg.eigvalsh(scale[:, None]*mat*scale)-1.
        rates = s.spectrum(z, e, j, 2)[0]
        np.testing.assert_allclose(rates, dense[-2:][::-1], atol=1e-11)

    def test_saved_blocks_and_sampling_controls(self):
        path = Path(__file__).resolve().parents[1]/"reports/bressloff-roll-limit.json"
        data = json.loads(path.read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        for row in data["rows"]:
            self.assertLess(row["residual"], 1e-12)
            self.assertLess(row["eigen_residual"], 1e-9)
            if row["offset"] == 0. or row["excess"] <= 2.:
                self.assertGreater(row["paired_rate"], 0.)
                self.assertGreater(row["transverse_rate"], 0.)
        self.assertEqual(len(data["secondary_crossings"]), 8)
        for row in data["secondary_crossings"]:
            expected = .01147437 if row["block"] == 0 else .06046
            self.assertAlmostEqual(row["excess"], expected, delta=.00004)
            self.assertLess(row["rates"][0], 0.)
            self.assertGreater(row["rates"][1], 0.)
            self.assertLess(abs(row["root_rate"]), 1.e-9)
            self.assertGreater(row["transverse_rate"], .003)
        self.assertEqual(len(data["apparent_crossings"]), 4)
        angular = {}
        for row in data["apparent_crossings"]:
            self.assertGreater(row["side_rates"][0], 0.)
            self.assertLess(row["side_rates"][1], 0.)
            self.assertLess(abs(row["transverse_rate"]), 1.e-9)
            self.assertEqual(len(row["all_other_rates"]), row["n"]//2+1)
            self.assertLess(max(row["all_other_rates"]), 0.)
            self.assertLess(row["paired_excess"], row["excess"])
            self.assertLess(abs(row["paired_root_rate"]), 1.e-9)
            self.assertGreater(row["leading_at_paired"], 0.)
            self.assertGreater(row["paired_positive_share"], .15)
            self.assertGreater(row["negative_share"], .15)
            if row["n"] == 41:
                angular[row["m"]] = row["excess"]
        self.assertGreater(angular[48]-angular[24], 3.)
        self.assertGreater(angular[72]-angular[48], 3.)


if __name__ == "__main__":
    unittest.main()
