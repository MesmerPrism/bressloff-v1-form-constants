import unittest

import numpy as np

import bressloff_matched_extension as matched


class MatchedExtensionTests(unittest.TestCase):
    def test_distance_uses_reverse_reference_rms(self):
        h = matched.b.Hexagon("even", 9, 48)
        reference = np.random.default_rng(42).standard_normal(h.mode.shape)
        shifted = 2*matched.odd_compare.fourier_shift(reference, [.16, -.25])
        result = matched.compare(h, reference, shifted)
        self.assertAlmostEqual(result["translation_adjusted_upper_distance"]["relative_distance"],1.,places=10)
        self.assertAlmostEqual(result["reverse_rms"],np.sqrt(np.mean(reference**2)))

    def test_rejects_replaced_reference(self):
        h = matched.b.Hexagon("even", 9, 48)
        with self.assertRaises(ValueError):
            matched.check_reference(h, np.zeros(h.mode.shape), {"rms": .5, "excess": .1})

    def test_lower_bound_invariant_under_permutation(self):
        u = np.array([3., 4., 1.])
        v = np.array([1., 3., 4.])
        self.assertEqual(matched.odd_compare.magnitude_lower_bound(np.sort(u), np.sort(v),1.),0.)
