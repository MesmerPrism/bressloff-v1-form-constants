import unittest
import numpy as np
import bressloff_orbit_distance as study


class OrbitDistanceTest(unittest.TestCase):
    def test_twelve_actions_and_axes(self):
        actions = list(study.symmetries(48))
        self.assertEqual(len(actions), 12)
        self.assertEqual(len({(a["handed"], a["turn"]) for a in actions}), 12)
        for a in actions:
            self.assertEqual(sorted(a["axes"].tolist()), list(range(48)))

    def test_grid_padding_preserves_negative_frequencies(self):
        x = np.arange(9)[:, None, None] * 2*np.pi / 9
        u = np.broadcast_to(np.cos(4*x), (9, 9, 3))
        v = np.broadcast_to(np.cos(4*x + .37), u.shape)
        result = study.correlation_bracket(u, v, grid=71)
        exact = .5*np.cos(4*np.arange(71)*2*np.pi/71 + .37).max()
        self.assertAlmostEqual(result['grid_lower'], exact)
        self.assertLessEqual(result['lower'], .5 + 1e-14)
        self.assertGreaterEqual(result['upper'], .5)

    def test_translation_recovery(self):
        rng = np.random.default_rng(4)
        u = rng.normal(size=(15, 15, 6))
        v = np.roll(u, (3, -2), axis=(0, 1))
        result = study.orbit_distance(u, v, grid=128)
        self.assertLess(result["best"]["relative_distance_upper"], 1e-6)
        self.assertGreaterEqual(result["best"]["relative_distance_lower"], 0.)

    def test_known_reflection_and_rotation(self):
        rng = np.random.default_rng(7)
        coeff = np.zeros((15, 15, 6), complex)
        coeff[7, 7] = rng.normal(size=6)
        coeff[8, 7] = rng.normal(size=6) * .2
        coeff[7, 8] = rng.normal(size=6) * .2
        u = np.fft.ifft2(np.fft.ifftshift(coeff, axes=(0, 1)), axes=(0, 1), norm="forward").real
        action = list(study.symmetries(6))[9]
        vcoeff = study.rotated_coefficients(coeff, np.array(action["matrix"]), action["axes"])
        v = np.fft.ifft2(np.fft.ifftshift(vcoeff, axes=(0, 1)), axes=(0, 1), norm="forward").real
        result = study.orbit_distance(u, v, grid=128)
        self.assertLess(result["best"]["relative_distance_upper"], 1e-7)

    def test_zero_extension_does_not_wrap(self):
        coeff = np.zeros((9, 9, 3), complex)
        coeff[8, 0, 0] = 1.
        rotated = study.rotated_coefficients(coeff, study.R, np.arange(3))
        self.assertEqual(float(np.sum(abs(rotated))), 0.)

    def test_full_norms_are_not_rescaled(self):
        u = np.ones((9, 9, 3))
        v = 2 * u
        result = study.orbit_distance(u, v, grid=64)
        self.assertAlmostEqual(result["reference_rms"], 1.)
        self.assertAlmostEqual(result["candidate_rms"], 2.)
        self.assertAlmostEqual(result["best"]["relative_distance_lower"], 1.)


if __name__ == "__main__":
    unittest.main()
