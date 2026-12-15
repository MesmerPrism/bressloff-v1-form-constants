import unittest

import numpy as np

from bressloff_mixed_plane import (CUTOFF, high_mask, manufactured_schur,
                                   schur_span_bound, weighted_high_gram)


class MixedPlaneTests(unittest.TestCase):
    def test_centered_dc_has_no_high_weight(self):
        bases = [np.zeros((5, 5, 1), complex), np.zeros((5, 5, 1), complex)]
        bases[0][2, 2, 0] = 1.
        bases[1][2, 2, 0] = 1j
        gamma = np.ones((5, 5))
        self.assertEqual(weighted_high_gram(bases, gamma, cutoff=1).tolist(),
                         [[0j, 0j], [0j, 0j]])

    def test_centered_signed_high_mode_uses_native_gamma(self):
        bases = [np.zeros((5, 5, 1), complex), np.zeros((5, 5, 1), complex)]
        # Centered index k=+2 is position 4 for N=5; after ifftshift it is
        # native FFT position 2.  Give that native point gamma=1/4.
        bases[0][4, 2, 0] = 1.
        bases[1][4, 2, 0] = -1j
        gamma = np.ones((5, 5))
        gamma[2, 0] = .25
        gram = weighted_high_gram(bases, gamma, cutoff=1)
        self.assertAlmostEqual(gram[0, 0].real, 4.)
        self.assertAlmostEqual(gram[0, 1].imag, -4.)

    def test_high_mask_matches_centered_native_conversion(self):
        centered = (np.abs(np.arange(-(5//2), 5//2 + 1)[:, None]) > 1) | (np.abs(np.arange(-(5//2), 5//2 + 1)[None, :]) > 1)
        self.assertTrue(np.array_equal(np.fft.ifftshift(centered), high_mask(5, 1)))

    def test_exact_dense_schur_is_covered(self):
        bound, exact = manufactured_schur()
        self.assertLessEqual(bound, exact + 1e-12)

    def test_complex_cross_term_is_retained(self):
        gram = np.array([[1.0, .2 + .1j], [.2 - .1j, 1.1]])
        high = np.diag([.7, .3]).astype(complex)
        result = schur_span_bound(gram, [-.4, -.2], [.001, .002], high,
                                  np.full((2, 2), .4), .5)
        self.assertAlmostEqual(result["cross_term"][0], .2)
        self.assertAlmostEqual(result["cross_term"][1], .1)
        self.assertGreater(result["generalized_lower"], 0.)

    def test_invalid_states_rejected(self):
        with self.assertRaises(ValueError):
            schur_span_bound(np.eye(2), [0., -.2], [.1, .1], np.eye(2),
                             np.full((2, 2), .4), .5)
        with self.assertRaises(ValueError):
            schur_span_bound(np.zeros((2, 2)), [-.2, -.1], [.1, .1], np.eye(2),
                             np.full((2, 2), .4), .5)


if __name__ == "__main__":
    unittest.main()
