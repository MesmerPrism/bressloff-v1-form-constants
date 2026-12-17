import json
import math
import unittest

import numpy as np

from bressloff_midpoint_bernstein import interpolate_residual


class BernsteinTests(unittest.TestCase):
    def test_arbitrary_span_scales_remainder_and_reuses_seventeen_samples(self):
        for t_min, t_max in ((1.5, 9.5), (-7.25, -0.75), (-0.9, 0.9)):
            calls = []

            def residual(t):
                calls.append(t)
                return t**4

            report = interpolate_residual(residual, 8.0, t_min=t_min, t_max=t_max)
            self.assertEqual(len(calls), 17)
            self.assertEqual(len(set(calls)), 17)
            width = (t_max - t_min) / 4.0
            self.assertAlmostEqual(report["intervals"][0]["remainder"], 8.0 * width**5 / 25600.0)
        self.assertAlmostEqual(report["unit_remainder_factor"], 1.0 / 25600.0)

    def test_vector_quartic_and_quintic_remainder(self):
        def vector(t):
            return np.array([3*t**4 - t, -t**5])
        report = interpolate_residual(vector, 120.0 / math.sqrt(2),
                                      verify_eighth_points=True)
        self.assertEqual(report["callback_calls"], 33)
        for item in report["intervals"]:
            for probe in item["eighth_point_verification"]["points"]:
                self.assertAlmostEqual(probe["interpolant"][0], vector(probe["t"])[0])
                self.assertLess(probe["error_rms"], item["remainder"])

    def test_default_mode_retains_full_json_arrays(self):
        item = interpolate_residual(lambda t: np.array([t, -t]), 1.0)["intervals"][0]
        self.assertIn("samples", item)
        self.assertIn("controls", item)

    def test_compact_mode_omits_arrays_and_keeps_rms_summaries(self):
        report = interpolate_residual(
            lambda t: np.array([t, -2.0 * t, 0.5]), 1.0,
            compact=True, verify_eighth_points=True,
        )
        item = report["intervals"][0]
        self.assertNotIn("samples", item)
        self.assertNotIn("controls", item)
        self.assertEqual(len(item["sample_rms"]), 5)
        self.assertEqual(len(item["control_rms"]), 5)
        probe = item["eighth_point_verification"]["points"][0]
        self.assertNotIn("value", probe)
        self.assertNotIn("interpolant", probe)
        self.assertIn("value_rms", probe)
        self.assertIn("interpolant_rms", probe)
        json.dumps(report)

    def test_rejects_empty_complex_nonfinite_and_overflow_inputs(self):
        callbacks = (
            lambda _t: np.array([]),
            lambda _t: np.array([1.0 + 2.0j]),
            lambda _t: np.array([math.nan]),
            lambda _t: np.array([1e308, 1e308]),
        )
        for callback in callbacks:
            with self.subTest(callback=callback):
                with self.assertRaises(ValueError):
                    interpolate_residual(callback, 1.0)

    def test_rejects_nonfinite_or_nonpositive_spans(self):
        for kwargs in (
            {"t_min": 0.0, "t_max": 1.e90},
            {"t_min": 1.0, "t_max": math.nextafter(1.0, 2.0)},
            {"t_min": math.nan, "t_max": 2.0},
            {"t_min": 0.0, "t_max": math.inf},
            {"t_min": 2.0, "t_max": 2.0},
            {"t_min": 3.0, "t_max": 2.0},
            {"t_min": 0.0j, "t_max": 2.0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    interpolate_residual(lambda _t: 0.0, 1.0, **kwargs)


if __name__ == "__main__":
    unittest.main()
