import unittest

import numpy as np

import bressloff_tail_convolution as tail


class TailConvolutionTests(unittest.TestCase):
    def test_supported_grid_rule_covers_both_snapshot_sizes(self):
        self.assertEqual(tail.grid_side(243), 1945)
        self.assertEqual(tail.grid_side(279), 2233)
        with self.assertRaises(ValueError):
            tail.grid_side(245)

    def test_tail_bound_rejects_invalid_geometry_and_is_positive(self):
        with self.assertRaises(ValueError):
            tail.tail_l1_bound(5, 5, 0.1, 0.2)
        with self.assertRaises(ValueError):
            tail.tail_l1_bound(5, 41, 0.0, 0.2)
        value = tail.tail_l1_bound(5, 41, 0.1, 0.2)
        self.assertGreater(value, 0.0)

    def test_full_convolution_matches_direct_centered_convolution(self):
        slope = np.array([[1 + 1j, 2, 0], [3, 4 - 1j, 5], [0, 6, 7]], complex)
        vector = np.array([[2, 0, 1], [1, -1, 0], [0, 2, 3]], complex)
        got = tail.full_centered_convolution(slope, vector)
        expected = np.zeros((5, 5), complex)
        for i in range(3):
            for j in range(3):
                for a in range(3):
                    for b in range(3):
                        expected[i + a, j + b] += slope[i, j] * vector[a, b]
        np.testing.assert_allclose(got, expected, atol=1e-12, rtol=1e-12)

    def test_projected_norm_rejects_inconsistent_shapes(self):
        with self.assertRaises(ValueError):
            tail.project_high_and_first(np.zeros((2, 4, 4), complex), 3)

    def test_streamed_zero_field_has_no_omitted_component(self):
        field = np.zeros((tail.M, 3, 3))
        vector = np.zeros_like(field)
        vector[:, 1, 1] = 1 / np.sqrt(tail.M)
        high, first = tail.stream_full_projection(field, vector, 5, 3)
        self.assertAlmostEqual(high, 0.0, places=12)
        self.assertAlmostEqual(first, 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
