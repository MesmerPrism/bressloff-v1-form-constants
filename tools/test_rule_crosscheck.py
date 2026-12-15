import unittest

import numpy as np

from rule_crosscheck import periodic_state, multipliers, crossings


class RuleCrosscheck(unittest.TestCase):
    def test_constant_orbit_and_zero_mode(self):
        state, residual = periodic_state(60., amplitude=0.)
        self.assertLess(residual, 1e-9)
        # Independent analytic solution exp(TJ) of the unforced, uniform mode.
        slopes = state * (1. - state)
        jacobian = (slopes[:, None] * [[10., -8.5], [12., -3.]] - np.eye(2)) / [[10.], [20.]]
        expected = np.exp(60. * np.linalg.eigvals(jacobian))
        actual = multipliers(60., state, [0.], amplitude=0.)[0]
        np.testing.assert_allclose(np.sort_complex(actual), np.sort_complex(expected), atol=1e-8)

    def test_crossings_at_both_polarities(self):
        for period, sign in ((60., -1), (110., 1)):
            state, residual = periodic_state(period)
            self.assertLess(residual, 1e-9)
            roots = crossings(period, state, np.linspace(0.5, 4., 29), sign)
            self.assertEqual(len(roots), 2)
            for pair in multipliers(period, state, roots):
                self.assertLess(min(abs(pair - sign)), 1e-7)


if __name__ == "__main__":
    unittest.main()
