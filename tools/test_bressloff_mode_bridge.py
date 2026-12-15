import unittest
import numpy as np
import bressloff_mode_bridge as study


class ModeBridgeTests(unittest.TestCase):
    def test_metric_normalization(self):
        self.assertAlmostEqual(float(np.linalg.norm(study.metric_normalize(np.array([3., 4.]), lambda x: x))), 1.)

    def test_targets_and_factors_are_bounded(self):
        self.assertEqual(study.FACTORS, (3, 5, 7))
        self.assertEqual(study.TARGET_GAINS, (.0875, .0925, .09625, .10))

    def test_invalid_slope_rejected(self):
        for metric in (lambda x: -x, lambda x: 0*x):
            with self.assertRaises(ValueError):
                study.metric_normalize(np.array([1., 0.]), metric)

    def test_metric_scaling_invariance(self):
        v = np.array([3., 4.])
        metric = lambda x: np.array([.25, 4.])*x
        w = study.metric_normalize(v,metric)
        self.assertAlmostEqual(w @ metric(w), 1.)
        np.testing.assert_allclose(w, study.metric_normalize(3*v,metric))
