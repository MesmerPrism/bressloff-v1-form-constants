import unittest

import numpy as np

from bressloff_schur_gap import (
    third_eigenvalue,
    generalized_lower_bound,
    coupling_sigma_from_gram,
)


class SchurGapTests(unittest.TestCase):
    def test_third_eigenvalue_excludes_translation_pair(self):
        values = np.array([-1e-12, 2e-12, 0.001, 0.004, 0.01])
        self.assertEqual(third_eigenvalue(values), 0.001)

    def test_coupling_sigma_comes_from_reconstruction_gram(self):
        gram = np.diag([4.0, 9.0, 1.0])
        self.assertAlmostEqual(coupling_sigma_from_gram(gram), 3.0)

    def test_generalized_bound_is_conservative_after_two_modes(self):
        result = generalized_lower_bound(0.004, 0.0002, 0.02, 0.1, 2.0)
        self.assertAlmostEqual(result, min(0.004 - 0.0002, 0.02) / (0.1 * 2.0))


if __name__ == "__main__":
    unittest.main()
