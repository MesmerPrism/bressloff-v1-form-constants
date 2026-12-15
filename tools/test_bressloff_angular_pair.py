import json
from pathlib import Path
import unittest

import numpy as np

import bressloff_angular_pair as pair


class AngularPairTests(unittest.TestCase):
    def test_real_nyquist_interpolation_recovers_even_samples(self):
        x = np.arange(2 * 3 * 48, dtype=float).reshape(2, 3, 48)
        lifted, metrics = pair.interpolation_measurement(x)
        self.assertEqual(lifted.shape, (2, 3, 96))
        self.assertLess(metrics["coarse_recovery_rms"], 1e-12)
        self.assertLess(metrics["coarse_recovery_max"], 1e-12)

    def test_triangle_bound_contains_constructed_difference(self):
        rng = np.random.default_rng(4)
        a = rng.standard_normal((3, 3, 2))
        b = rng.standard_normal((5, 5, 2))
        result = pair.triangle_bounds(a, b, 0.2, 0.3, target_n=5)
        self.assertLessEqual(result["normalized_field_rms_change_lower"], result["normalized_field_rms_change_upper"])
        self.assertGreaterEqual(result["correction_triangle_budget_rms"], 0.5)
        x = a + 0.2
        y = b - 0.3
        actual = pair.rms(y-pair.spatial_resample(x,5))/pair.rms(y)
        self.assertLessEqual(result["normalized_field_rms_change_lower"],actual)
        self.assertGreaterEqual(result["normalized_field_rms_change_upper"],actual)

    def test_pair_rejects_bad_coarse_field_or_residual(self):
        data=json.loads((Path(__file__).parents[1]/"reports/bressloff-angular-pair.json").read_bytes())
        row=data["n243_alternative"]
        meta=dict(q=data["shared_q"],mu=data["shared_mu"],schedule={"nodes":2273},
                  sha256="8beb6f0dca5637ea3ba913ab4580ed3bab932095fed5807d24a2488cec2f7edb")
        pair.check_correction(row,243,meta)
        for invalid in [dict(status="alternative_stalled"),dict(source_sha256="wrong"),
                        dict(fresh_map_validation={"max":1e-10}),dict(mu=1.)]:
            with self.assertRaises(ValueError):
                pair.check_correction(row | invalid,243,meta)
        self.assertLess(data["criterion_0_1_percent"]["bound_percent"][1],0.1)

    def test_metadata_contract(self):
        self.assertEqual(pair.ARCHIVE_SHA256, "02f2e2023bad290866121a4016abe1ab3a4ad2259a0d3f511b77783782a994fe")
        self.assertEqual(pair.SOURCE_SHA256, "c4d0ba00c0dd0a397744ccbd5380c078e4bd5a84b31d100df2f8fdc7feb62129")


if __name__ == "__main__":
    unittest.main()
