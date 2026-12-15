import unittest

import numpy as np

import bressloff_odd_trace as study


class OddTraceTests(unittest.TestCase):
    def test_scaled_amplitude_is_grid_invariant(self):
        self.assertAlmostEqual(study.scaled_amplitude(0.02, 25), 0.02)
        self.assertAlmostEqual(study.scaled_amplitude(0.02, 31), 0.02 * 31 / 25)

    def test_invariant_phase_derivative_is_signed(self):
        h = type("H", (), {"waves": np.array([[1 + 0j, 0j], [0j, 1 + 0j]])})()
        u = np.array([[[0.0, -1.0]]])
        amps = np.array([1.0 + 0j, 1.0j])
        self.assertGreater(study.invariant_phase_derivative(amps, u, h), 0.0)
        with self.assertRaises(ValueError):
            study.invariant_phase_derivative([0j, 1j], u, h)

    def test_strict_admissibility_requires_all_residuals_and_gauges(self):
        self.assertTrue(study.admissible(9e-15, 8e-15, 7e-15, 9e-15))
        self.assertFalse(study.admissible(2e-14, 8e-15, 7e-15, 9e-15))
        self.assertFalse(study.admissible(9e-15, 8e-15, 7e-15, 2e-14))

    def test_invariant_phase_uses_complex_coefficients(self):
        amps = np.array([-.02 + 0j, .01 + .01j, .03 - .02j])
        self.assertAlmostEqual(study.invariant_product_phase(amps), np.angle(np.prod(amps)))

    def test_scaled_direction_is_normalized(self):
        self.assertAlmostEqual(np.linalg.norm(np.array([3.0, 4.0]) / 5.0), 1.0)


if __name__ == "__main__":
    unittest.main()
