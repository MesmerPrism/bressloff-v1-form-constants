import unittest

import numpy as np

import bressloff_spatial_step as step


class ModeTests(unittest.TestCase):
    def test_frozen_windows_file_and_git_checkout_match(self):
        forecasts = step.frozen_predictions()
        self.assertEqual(forecasts["first"]["estimate"], -3.8666260864614196e-7)
        path = step.Path(step.__file__).resolve().parents[1] / "reports/bressloff-spatial-tail.json"
        lf = path.read_bytes().replace(b"\r\n", b"\n")
        for data in (lf, lf.replace(b"\n", b"\r\n")):
            self.assertEqual(step.checked_forecast(data), forecasts)
        with self.assertRaises(ValueError):
            step.checked_forecast(lf.replace(b"3.866626", b"3.866627"))

    def setUp(self):
        self.x = np.zeros((3, 3, 2))
        self.x[1, 1, 0] = 1.
        self.y = np.zeros((5, 5, 2))
        self.y[2, 2, 0] = -.8
        self.y[0, 0, 0] = .6

    def test_sign_invariant_new_shell(self):
        result = step.motion(self.x, self.y)
        self.assertAlmostEqual(result["absolute_cosine"], .8)
        self.assertAlmostEqual(result["shell_norm"], .6)
        self.assertAlmostEqual(result["retained_change_norm"], .2)
        self.assertAlmostEqual(result["squared_change"], .4)
        self.assertAlmostEqual(result["shell_fraction_of_squared_change"], .9)
        self.assertEqual(step.motion(-self.x, self.y), result)

    def test_identical_after_embedding(self):
        self.y.fill(0.)
        self.y[2, 2, 0] = -1.
        result = step.motion(self.x, self.y)
        self.assertEqual(result["squared_change"], 0.)
        self.assertIsNone(result["shell_fraction_of_squared_change"])

    def test_reject_incompatible_or_unnormalized_vectors(self):
        for x,y in [(self.x, self.x), (self.x, self.y[:4,:4]), (self.x, self.y[..., :1]),
                    (self.x, 2*self.y), (self.x, np.nan*self.y), (self.y, self.x)]:
            with self.assertRaises(ValueError):
                step.motion(x,y)

    def test_previous_pair_input(self):
        item, _ = step.input_for(387, "neighbor")
        self.assertEqual(item["n"],387)
        self.assertLess(item["rate"],0)

    def test_forecast_keeps_source_band_and_observation_uncertainty_distinct(self):
        prediction = dict(estimate=-1., interval=[-1.05,-.95], asymptote=-.9)
        observation = dict(rate=-1.06, radius=.02)
        result = step.score(prediction, observation)
        self.assertFalse(result["point_in_forecast_band"])
        self.assertTrue(result["intervals_overlap"])
        self.assertAlmostEqual(result["relative_error"], .06/1.06)
        self.assertAlmostEqual(result["projected_remaining_fraction"], .16/1.06)
        self.assertAlmostEqual(result["distance_between_intervals"], 0.)
        other = step.score(prediction, dict(rate=-1.2,radius=.01))
        self.assertAlmostEqual(other["distance_between_intervals"], .14)
        for r in (-1., float("nan"), 1.06):
            with self.assertRaises(ValueError):
                step.score(prediction, dict(rate=-1.06,radius=r))

    def test_refuse_mismatched_metadata(self):
        from unittest.mock import patch
        original = step.read
        for key,value in [("bias",0.),("aperture_nodes",4002),("shift",[0.,0.])]:
            def bad(name):
                document = original(name)
                if name == "spatial-modes-387":
                    document["first"][key] = value
                return document
            with patch.object(step,"read",side_effect=bad):
                with self.assertRaises(ValueError):
                    step.input_for(387, "first")
