import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import bressloff_translation_33 as adapter


class Translation33Guards(unittest.TestCase):
    def test_config_and_band_endpoints(self):
        self.assertEqual(adapter.N33Config().shape, (33, 33, 96))
        self.assertEqual(adapter.N33Config().order, 297)
        bands = adapter.replay_bands()
        self.assertEqual(bands["principal"], [[1e-4, 5e-4], [7e-5, 4.5e-4],
                                                [8e-5, 4.5e-4], [1e-4, 4e-4]])
        self.assertEqual(bands["inner"], [3.7e-5, 7e-5])
        self.assertEqual(len(bands["geometric"]), 20)

    def test_field_guard_checks_shape_and_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "field.npy"
            np.save(path, np.zeros((33, 33, 96)))
            with self.assertRaisesRegex(ValueError, "field digest"):
                adapter.validate_field(path, expected_sha256="wrong")

    def test_schur_guard_requires_all_2178_ordinary_values_and_order(self):
        values = np.linspace(0.0, 1.0, 2178).tolist()
        row = {"n": 33, "m": 96, "response_grid": 165, "aperture_nodes": 297,
               "slope_range": [0.6, 1.0],
               "stationary_5n_7n": {"5": {"max": 1e-13, "rms": 1e-14},
                                     "7": {"max": 2e-13, "rms": 2e-14}},
               "high_coercivity_bound": {"coercivity": 0.02},
               "high_reconstruction": {"max_relative_residual": 1e-12,
                                       "max_absolute_residual": 1e-9,
                                       "coupling_sigma_max_CinvB": 0.09,
                                       "coupling_sigma_residual_uncertainty": 0.01,
                                       "coupling_sigma_upper": 0.1},
               "schur_eigenvalues": values,
               "ordinary_third_schur_eigenvalue_after_two": values[2],
               "ordinary_schur_excluded_modes": 2,
               "error_budget": {"action_error": 1e-6,
                                "diagonalization_residual": 1e-12,
                                "combined": 1.000001e-6},
               "conditional_full_minus_J_lower_bound_after_two": 0.001}
        from bressloff_angular_rate import Q, MU, BIAS
        report = {"format": "bressloff-schur-33-v1", "q": Q, "mu": MU,
                  "bias": BIAS, "source": {"shape": [33, 33, 96], "sha256": "x"},
                  "row": row}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "schur.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            checked = adapter.validate_schur_report(path, "x")
            self.assertEqual(checked["dimension"], [33, 33, 96])
            row["high_reconstruction"]["max_relative_residual"] = 1e-11
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "relative residual"):
                adapter.validate_schur_report(path, "x")
            row["high_reconstruction"]["max_relative_residual"] = 1e-12
            row["schur_eigenvalues"] = values[:-1]
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "2178"):
                adapter.validate_schur_report(path, "x")

    def test_ordinary_complement_does_not_use_generalized_spectrum(self):
        result = adapter.ordinary_complement_bound(
            third_schur=0.004, action_error=0.0002, high_block=0.02,
            lift_cost=0.1, inertia_margin=0.0001, floating_margin=5e-6)
        self.assertFalse(result["uses_generalized_spectrum"])
        self.assertAlmostEqual(result["lower_bound"],
                               min(0.0037, 0.02) / 1.1**2 - 5e-6)

    def test_post_analysis_weyl_requires_measured_a0_ordering(self):
        evidence = {"full_complement_lower": 0.01}
        control = {"ordinary_low_projected_block": [[-1e-6, 0.0], [0.0, 2e-6]],
                   "basis_defect": 1e-7, "initial_weyl_rhs": 0.0099999}
        result = adapter.post_analysis_weyl(control, evidence)
        self.assertTrue(result["weyl_ordering_satisfied"])

    def test_expected_module_is_lazy_and_missing_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ImportError, "bressloff_schur_33"):
                adapter.load_n33_operator(Path(folder))

    def test_pause_checks_each_active_round(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "Figure38-124" / "PAUSE"
            for version in (123, 124, 125):
                marker = Path(folder) / f"Figure38-{version}" / "PAUSE"
                marker.parent.mkdir()
                marker.touch()
                self.assertTrue(adapter.pause_requested(target))
                marker.unlink()
                self.assertFalse(adapter.pause_requested(target))

    def test_installed_operator_matches_dense_on_zero_and_nonzero_shifts(self):
        operator_type = adapter.load_n33_operator(HERE)
        field = np.ones((33, 33, 96), dtype=float)
        probe = np.random.default_rng(3301).standard_normal((1089, 96))
        for shift in ((0.0, 0.0), (1.7e-4, -2.3e-4)):
            op = operator_type(field, shift=shift, allow_synthetic=True)
            np.testing.assert_allclose(op.S(probe), op.direct_S(probe), rtol=2e-12, atol=2e-12)
            self.assertEqual(op.shift, shift)


if __name__ == "__main__":
    unittest.main()
