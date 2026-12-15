import unittest

import numpy as np

from bressloff_concordance import compare, kernels, signed_spectrum, study


class ConcordanceTests(unittest.TestCase):
    def test_constant_contributes_twice_in_even_and_never_odd(self):
        # -1, 0, 1 with only nearest-neighbour coupling. The odd
        # eigenvalue is exactly 3, the larger even root is 2+sqrt(1+8b²).
        local = np.array([1., 3.])
        lateral = np.array([0., 2., 0.])
        vals = signed_spectrum(local, lateral, .125)
        self.assertAlmostEqual(vals["odd"], 3)
        self.assertAlmostEqual(vals["even"], 2 + np.sqrt(1 + 8*.125**2))
        rows = compare(local, lateral)
        self.assertAlmostEqual(rows["even"]["signed_limit"], 4., places=6)
        self.assertAlmostEqual(rows["even"]["literal_eq29"], 8.)
        self.assertAlmostEqual(rows["odd"]["signed_limit"], 0., places=7)

    def test_no_lateral_directionality_at_q_zero(self):
        local, lateral = kernels(0., 3., 60., 10)
        np.testing.assert_array_equal(lateral, 0.)
        for row in compare(local, lateral).values():
            self.assertEqual(row["literal_eq29"], 0.)
            self.assertAlmostEqual(row["signed_limit"], 0., places=8)

    def test_normalization_effect_isolated(self):
        for case in study()["cases"]:
            for parity, row in case["branches"].items():
                self.assertAlmostEqual(row["signed_limit"], row["normalized"], places=8)
                self.assertAlmostEqual(row["literal_eq29"] - row["normalized"],
                                       row["constant_term"], places=10)
                self.assertEqual(row["constant_term"] > 0, parity == "even")

    def test_mixed_signs_and_rescaling(self):
        local, lateral = kernels(1., 3., 0., 10)
        rows = compare(local, lateral)
        for parity, row in compare(local/local[1], lateral).items():
            self.assertAlmostEqual(row["signed_limit"],
                                   local[1] * rows[parity]["signed_limit"], places=8)


if __name__ == "__main__":
    unittest.main()
