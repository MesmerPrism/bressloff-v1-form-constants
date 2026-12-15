import unittest
import numpy as np

from geometry_audit import compare_harmonics


class RotationTest(unittest.TestCase):
    def test_wrapped_spoke_orientation(self):
        theta = np.arange(720) * np.pi / 360
        x = np.cos(36 * theta)
        # Nine degrees is equivalent to minus one degree for 36 spokes.
        y = np.cos(36 * (theta - np.deg2rad(9)))
        self.assertAlmostEqual(compare_harmonics(x, y, 36)[0], 1)

    def test_unrelated_frequency_has_no_angle(self):
        theta = np.arange(720) * np.pi / 360
        self.assertIsNone(compare_harmonics(np.cos(3 * theta), np.cos(36 * theta), 36))

    def test_under_sampled_frequency_is_rejected(self):
        with self.assertRaises(ValueError):
            compare_harmonics(np.ones(24), np.ones(24), 36)


if __name__ == "__main__":
    unittest.main()
