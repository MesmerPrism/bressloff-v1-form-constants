"""Checks for periodic shooting and normalization probes."""
import unittest

import numpy as np

from driven_resolution import Field, nicks_gain, project, solve, spectral_bound


class DrivenResolutionTests(unittest.TestCase):
    def test_operator_bounds(self):
        self.assertAlmostEqual(spectral_bound(1), .75 * 4**(-1/3))
        self.assertGreater(spectral_bound(3), 1)
        field = Field(160, 8)
        wave = np.ones_like(field.static) * np.cos(2*np.pi*np.arange(8)/8)
        np.testing.assert_allclose(field.kernel(wave), (np.exp(-.16)-np.exp(-.64))*wave,
                                   atol=1e-14)

    def test_linear_periodic_solution(self):
        field = Field(160, 8, "linear")
        state, result = solve(field, 32)
        # Include the spatially dependent response to the oscillating drive.
        decay = 1-field.gain
        mask = np.broadcast_to(field.drive, field.static.shape)
        expected = np.fft.irfft2(np.fft.rfft2(field.static)/decay
                                 + np.fft.rfft2(mask)*decay/(3600+decay**2)) - mask/3601
        self.assertLess(np.max(abs(state-expected)), 2e-8)
        self.assertTrue(result["verified"])

    def test_high_gain_reintegration(self):
        field = Field(160, 8)
        state, result = solve(field, 384)
        self.assertLess(result["closure"], 1e-10)
        self.assertLess(result["verification_closure"], 1e-8)
        self.assertGreater(np.max(abs(state-field.static)), .5)
        self.assertFalse(result["uniqueness_certified"])

    def test_projection_preserves_discontinuous_input(self):
        coarse, fine = Field(160, 8), Field(320, 16)
        wave = np.cos(2*np.pi*coarse.x[:, None]/5)
        elevated = project(coarse.static+wave, coarse, fine)
        np.testing.assert_allclose(elevated, fine.static+np.cos(2*np.pi*fine.x[:, None]/5),
                                   atol=3e-6)

    def test_sensitivity_to_initial_pattern(self):
        field = Field(320, 16)
        a, b = [solve(field, 24, seed)[0] for seed in (0., .3)]
        self.assertGreater(np.sqrt(np.mean((a-b)**2)), .25)

    def test_balanced_and_truncated_kernels(self):
        row = nicks_gain(16.53, 128)
        self.assertLess(row["analytic_max"], .779)
        refined = nicks_gain(16.53, 256)
        self.assertLess(abs(refined["periodized_dc"]), 1e-4)
        self.assertLess(refined["periodized_symbol_error"], row["periodized_symbol_error"]/6)
        self.assertGreater(row["sampled_dc"], 1e-3)
        self.assertGreater(row["centered_decay_margin"], .08)

    def test_narrow_domain_truncation(self):
        row = nicks_gain(62.84, 256, 4.14)
        self.assertGreater(row["sampled_dc"], .44)
        self.assertLess(row["periodized_dc"], .001)
        self.assertGreater(row["sampled_difference_margin"], .09)
        self.assertGreater(row["periodized_difference_margin"], .10)


if __name__ == "__main__":
    unittest.main()
