import json
import os
import sys
from pathlib import Path

import numpy as np
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bressloff_translation_27 as adapter


class Translation27Tests(unittest.TestCase):
  def test_config_does_not_mutate_weighted_module_globals(self):
    import bressloff_translation_weighted
    tools = Path(bressloff_translation_weighted.__file__).parent
    weighted = adapter.load_weighted_module(Path(tools))
    before = (weighted.N, weighted.M, weighted.FLOATING_MARGIN)
    config = adapter.N27Config()
    self.assertEqual(config.shape, (27, 27, 96))
    self.assertEqual((weighted.N, weighted.M, weighted.FLOATING_MARGIN), before)
    self.assertEqual(before, (21, 96, 5e-12))


  def test_field_guard_checks_actual_n27_digest(self):
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / "field.npy"
      np.save(path, np.zeros((27, 27, 96), dtype=float))
      with self.assertRaisesRegex(ValueError, "field digest"):
        adapter.validate_field(path, expected_sha256="not-the-digest")


  def test_provenance_requires_ordinary_schur_and_residual_fields(self):
    import tempfile
    report = {"format": "bressloff-schur-27-v1", "source": {"shape": [27, 27, 96], "sha256": "x"}}
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / "bressloff-schur-27.json"
      path.write_text(json.dumps(report), encoding="utf-8")
      with self.assertRaisesRegex(ValueError, "ordinary Schur"):
        adapter.validate_schur_report(path, "x")


  def test_true_schur_schema_fixture_accepts_full_ordinary_spectrum(self):
    import tempfile
    values = np.linspace(0.0, 1.0, 1458).tolist()
    row = {
      "n": 27, "m": 96, "response_grid": 135, "aperture_nodes": 242,
      "slope_range": [0.6, 1.0],
      "stationary_5n_7n": {"5": {"max": 1e-13, "rms": 1e-14}, "7": {"max": 2e-13, "rms": 2e-14}},
      "high_coercivity_bound": {"coercivity": 0.02},
      "high_reconstruction": {"max_relative_residual": 1e-10, "max_absolute_residual": 1e-9, "coupling_sigma_upper": 0.1},
      "schur_eigenvalues": values, "ordinary_third_schur_eigenvalue_after_two": values[2],
      "ordinary_schur_excluded_modes": 2,
      "error_budget": {"action_error": 1e-6, "diagonalization_residual": 1e-12, "combined": 1.001e-6},
      "conditional_full_minus_J_lower_bound_after_two": 0.001,
    }
    from bressloff_angular_rate import Q, MU, BIAS
    report = {"format": "bressloff-schur-27-v1", "q": Q, "mu": MU, "bias": BIAS,
              "source": {"shape": [27, 27, 96], "sha256": "x"}, "row": row}
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / "schur.json"
      path.write_text(json.dumps(report), encoding="utf-8")
      result = adapter.validate_schur_report(path, "x")
      for target, key, value in ((report, "mu", MU + 0.001), (row, "aperture_nodes", 241),
                                 (row["stationary_5n_7n"]["5"], "max", 2e-12)):
        previous, target[key] = target[key], value
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.subTest(key=key), self.assertRaises(ValueError):
          adapter.validate_schur_report(path, "x")
        target[key] = previous
    self.assertEqual(len(result["ordinary_spectrum_first_four"]), 4)
    self.assertTrue(result["generalized_spectrum_ignored"])


  def test_post_analysis_weyl_uses_measured_a0_and_e0(self):
    evidence = {"full_complement_lower": 0.01}
    control = {"ordinary_low_projected_block": [[-1e-6, 0.0], [0.0, 2e-6]],
               "basis_defect": 1e-7, "initial_weyl_rhs": 0.0099999,
               "weyl_ordering_satisfied": True}
    result = adapter.post_analysis_weyl(control, evidence)
    self.assertTrue(result["weyl_ordering_satisfied"])


  def test_full_ordinary_complement_bound_uses_third_minus_action_and_costs(self):
    result = adapter.ordinary_complement_bound(
        third_schur=0.004, action_error=0.0002, high_block=0.02, lift_cost=0.1,
        inertia_margin=0.0001, floating_margin=5e-6
    )
    self.assertAlmostEqual(result["lower_bound"], min(0.004 - 0.0002 - 0.0001, 0.02) / (1.1**2) - 5e-6)
    self.assertFalse(result["uses_generalized_spectrum"])


  def test_weighted_identity_smoke_with_n21_zero_field(self):
    import tempfile
    import bressloff_translation_weighted
    tools = Path(bressloff_translation_weighted.__file__).parent
    with tempfile.TemporaryDirectory() as folder:
      field_path = Path(folder) / "zero.npy"
      np.save(field_path, np.zeros((21,21,96)))
      result = adapter.smoke_n21(field_path, tools)
    self.assertEqual(result["shape"], [21, 21, 96])
    self.assertGreater(result["operator_h_norm"], 0.0)
    self.assertTrue(result["weighted_row_identity"])


  def test_replay_grid_has_four_principal_and_twenty_geometric_bands(self):
    bands = adapter.replay_bands(5e-4, 0.009859479091980988)
    self.assertEqual(len(bands["principal"]), 4)
    self.assertEqual(len(bands["geometric"]), 20)
    self.assertEqual(bands["inner"], [3.7e-5, 7e-5])


if __name__ == "__main__":
    unittest.main()
