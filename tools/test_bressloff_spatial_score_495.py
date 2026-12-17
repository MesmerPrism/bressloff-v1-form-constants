import copy
import importlib.util
import unittest
from pathlib import Path

TOOL = Path(__file__).with_name("bressloff_spatial_score_495.py")
SPEC = importlib.util.spec_from_file_location("score495", TOOL)
score495 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(score495)

MODELS = list(score495.MODELS)


def forecast_fixture():
    modes = {}
    for mode_name in score495.MODES:
        modes[mode_name] = {
            "points": [{"n": n, "m": 96, "rate": -1.0, "radius": 1e-12,
                        "field_sha256": "a" * 64} for n in score495.N_VALUES],
            "models": {
                name: {
                    "model": name, "estimate": -1.0, "model_limit": -0.9,
                    "numerical_uncertainty": 0.02,
                    "model_limit_numerical_uncertainty": 0.03,
                    "sensitivity_0p1_percent": {
                        "input_rate_fraction": 0.001,
                        "max_abs_estimate_delta": 0.001,
                        "max_abs_model_limit_delta": 0.0009,
                        "signed": [{"sign": -1, "estimate_delta": 0.001,
                                    "model_limit_delta": 0.0009},
                                   {"sign": 1, "estimate_delta": -0.001,
                                    "model_limit_delta": -0.0009}],
                    },
                }
                for name in MODELS
            },
            "primary_model": "inverse",
        }
    return {
        "format": score495.FORECAST_FORMAT,
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "blinded conditional M96 scalar forecast prepared before N495 modal results",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "target_n": 495, "m": 96, "models": MODELS, "primary_model": "inverse",
        "provenance": {"future_data_read": False, "forbidden_n495_or_newer_read": False},
        "modes": modes,
    }


def actual_fixture(first=-0.98, neighbor=-1.02):
    def mode(name, rate):
        return {
            "format": score495.ACTUAL_FORMAT,
            "aggregate_version": "bressloff-spatial-modes-495-aggregate-v1",
            "mode_schema": "step124-first-neighbor-v1",
            "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001",
            "implementation_status": f"N495 M96 {name} spatial mode refinement",
            "public_claim_level": "conditional numerical diagnostic",
            "rights_status": "generated summary metrics only",
            "phase": name, "kind": name,
            "false_claim_flags": {"calibration_claim_allowed": False,
                                   "stability_claim_allowed": False},
            "status": "converged", "output_written": True,
            "n": 495, "m": 96, "p": 1485, "q": score495.EXACT_Q,
            "mu": score495.EXACT_MU, "bias": 0.01,
            "shift": list(score495.EXACT_SHIFT), "aperture_nodes": 4698,
            "response_grid": "3N", "field_provenance_grid": "5N",
            "target_residual": 1e-11,
            "input": {"file": "m96-495.npy", "sha256": "f" * 64,
                      "shape": [495, 495, 96], "dtype": "float64"},
            "warm_start": {"file": f"{name}-459.npy", "sha256": "w" * 64,
                           "shape": [459, 459, 96], "source_n": 459},
            "eigenpair": {
                "shifted_rate": rate, "vector_sha256": ("1" if name == "first" else "2") * 64,
                "vector_norm": 1.0, "eigen_residual": 1e-12,
                "projected_residual": 1e-12,
                "original_full_unprojected_residual": 1e-12,
                "d_weighted_orthogonality": 1e-12,
                "independent_check": {"physical_residual": 1e-12,
                                       "metric_residual": 2e-12},
            },
        }
    first_mode, neighbor_mode = mode("first", first), mode("neighbor", neighbor)
    neighbor_mode["saved_mode"] = {"file": "first-495.npy",
                                    "sha256": first_mode["eigenpair"]["vector_sha256"]}
    return {
        "format": score495.ACTUAL_FORMAT,
        "aggregate_version": "bressloff-spatial-modes-495-aggregate-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "implementation_status": "assembled verified N495 spatial modes",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only", "status": "assembled",
        "calibration_claim_allowed": False, "stability_claim_allowed": False,
        "n": 495, "m": 96, "p": 1485, "q": score495.EXACT_Q,
        "mu": score495.EXACT_MU, "bias": 0.01, "shift": list(score495.EXACT_SHIFT),
        "aperture_nodes": 4698, "response_grid": "3N", "field_provenance_grid": "5N",
        "first": first_mode, "neighbor": neighbor_mode,
    }


class ScoreTests(unittest.TestCase):
    def test_scores_relative_error_and_separate_sensitivity(self):
        forecast = forecast_fixture()
        result = score495.score_documents(
            forecast, actual_fixture(), expected_freeze_hash=score495.freeze_sha256(forecast)
        )
        self.assertEqual(result["summary"]["prediction_count"], 14)
        row = result["modes"]["first"]["models"]["inverse"]
        self.assertAlmostEqual(row["relative_abs_error_to_actual"], abs(.02 / -.98))
        self.assertTrue(row["relative_error_le_0p1_percent_of_actual"] is False)
        self.assertTrue(row["uncertainty_aware_distinguishable"] is False)
        self.assertTrue(result["sensitivity_0p1_percent"]["first"]["inverse"]["separate_from_numerical_uncertainty"])
        self.assertFalse(result["calibration_claim_allowed"])
        self.assertFalse(result["stability_claim_allowed"])
        self.assertIn("reports/bressloff-spatial-score-495.json", result["reproducible_cli"])

    def test_zero_actual_rate_has_explicit_denominator_guard(self):
        forecast, actual = forecast_fixture(), actual_fixture(first=0.0, neighbor=0.0)
        result = score495.score_documents(
            forecast, actual, expected_freeze_hash=score495.freeze_sha256(forecast)
        )
        row = result["modes"]["first"]["models"]["inverse"]
        self.assertIsNone(row["relative_abs_error_to_actual"])
        self.assertFalse(row["relative_error_le_0p1_percent_of_actual"])
        self.assertTrue(row["zero_actual_denominator_guard"])

    def test_rejects_residual_role_field_and_swap_mismatches(self):
        actual = actual_fixture()
        actual["first"]["eigenpair"]["independent_check"]["physical_residual"] = 1e-11
        with self.assertRaisesRegex(ValueError, "residual"):
            score495.validate_actual(actual)
        actual = actual_fixture()
        actual["neighbor"]["saved_mode"]["sha256"] = "x" * 64
        with self.assertRaisesRegex(ValueError, "saved-mode"):
            score495.validate_actual(actual)
        actual = actual_fixture()
        actual["neighbor"]["input"]["sha256"] = "x" * 64
        with self.assertRaisesRegex(ValueError, "field"):
            score495.validate_actual(actual)

    def test_rejects_tampered_unfrozen_sensitivity_equation(self):
        forecast = forecast_fixture()
        forecast["modes"]["first"]["models"]["inverse"]["sensitivity_0p1_percent"]["max_abs_estimate_delta"] = 0.5
        with self.assertRaisesRegex(ValueError, "sensitivity"):
            score495.validate_forecast(forecast, expected_hash=score495.freeze_sha256(forecast))


if __name__ == "__main__":
    unittest.main()
