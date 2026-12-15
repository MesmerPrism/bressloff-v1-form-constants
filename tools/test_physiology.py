"""Tests of target extraction and frequency holdouts."""
import unittest

import numpy as np

from physiology import COMMIT, FREQUENCIES, START, extract, fit, score, splits


class PhysiologyTests(unittest.TestCase):
    def test_pinned_source(self):
        self.assertRegex(COMMIT, r"^[0-9a-f]{40}$")

    def test_trial_coherence_and_off_target(self):
        # Distinct phases across electrodes must survive aggregation.
        x = np.zeros((12, 8, 1114, 15))
        t = np.arange(1024)/256
        for row, f in enumerate(FREQUENCIES):
            x[row, :, START:START+1024] = f*np.cos(2*np.pi*f*t[None, :, None]
                                                    + np.arange(8)[:, None, None])
        x += 3
        attended, other = extract(x)
        np.testing.assert_allclose(attended, np.sort(FREQUENCIES), atol=1e-10)
        np.testing.assert_allclose(other, 0, atol=1e-10)
        x[..., :7] *= -1
        np.testing.assert_allclose(extract(x)[0], np.sort(FREQUENCIES)/15, atol=1e-10)

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            extract(np.zeros((12, 8, 1114, 14)))

    def test_folds_cover_each_point_once(self):
        for key in ("interleaved", "blocked"):
            held = splits(key)
            np.testing.assert_array_equal(np.sum(held, axis=0), np.ones(12))
            self.assertTrue(all(fold.sum() == 4 for fold in held))

    def test_held_values_do_not_affect_own_predictions(self):
        x = np.arange(12, dtype=float)+1
        held = splits("blocked")[1]
        a = score("resonance", x, "blocked")
        b = score("resonance", x + 17*held, "blocked")
        np.testing.assert_allclose(np.array(a["predicted"])[held], np.array(b["predicted"])[held])

    def test_exact_lowpass(self):
        f = np.sort(FREQUENCIES)
        y = 5/np.hypot(1, f/10)
        p, parameters = fit("single_pole", y, np.ones(12, dtype=bool))
        np.testing.assert_allclose(p, y, atol=1e-12)
        self.assertAlmostEqual(parameters["cutoff_hz"], 10)

    def test_constant_baseline(self):
        y = np.arange(1., 13.)
        result = score("constant", y, "blocked")
        np.testing.assert_allclose(result["predicted"], np.repeat([8.5, 6.5, 4.5], 4))


if __name__ == "__main__":
    unittest.main()
