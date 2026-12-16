import importlib.util
import bressloff_spatial_step_459 as spatial_step
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("angular_budget", ROOT / "tools" / "bressloff_angular_budget_459.py")
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def row(n, m, rate=-1.0, radius=0.01):
    transfer = {"n": n, "m": m, "aperture_nodes": 1,
                "original_metric_residual": radius / 2,
                "transferred_radius": radius}
    return {"n": n, "m": m, "field_sha256": f"f{n}{m}",
            "vector_sha256": f"v{n}{m}", "vector": "v.npy", "rate": rate,
            "residual": radius / 2, "field": "f.npy", "radius": radius,
            "transfer": transfer}


class AngularBudgetTests(unittest.TestCase):
    def test_real_reports_smoke_six_rows_and_independent_report_root(self):
        reports = Path(spatial_step.__file__).resolve().parents[1] / "reports"
        smoke = module.smoke_reports(reports)
        self.assertEqual(set(smoke), {"279-96-first", "279-96-neighbor",
                                      "279-120-first", "279-120-neighbor",
                                      "459-96-first", "459-96-neighbor"})

    def test_default_reports_path_is_repository_module_reports(self):
        expected = Path(spatial_step.__file__).resolve().parents[1] / "reports"
        self.assertEqual(module.default_reports(), expected)

    def test_sidecar_guard_rejects_stale_neighbor_first_hash(self):
        document = {"status": "converged", "output_written": True, "phase": "neighbor",
                    "kind": "neighbor", "n": 459, "m": 120, "p": 1377,
                    "q": module.Q, "mu": module.MU, "bias": module.BIAS,
                    "shift": list(module.SHIFT), "aperture_nodes": 4349,
                    "target_residual": module.TARGET,
                    "format": "bressloff-angular-modes-459-v1",
                    "model_family": "bressloff_orientation_hypercolumn",
                    "source_key": "bressloff-2001", "response_grid": "3N",
                    "field_provenance_grid": "5N",
                    "false_claim_flags": {"calibration_claim_allowed": False,
                                           "stability_claim_allowed": False,
                                           "source_figure_claim_allowed": False},
                    "input": {"file": "m120-459.npy", "sha256": "field", "shape": [459, 459, 120], "dtype": "float64"},
                    "warm_start": {"file": "warm.npy", "sha256": "warm", "shape": [459, 459, 96],
                                    "source_n": 459, "source_m": 96},
                    "eigenpair": {"vector_sha256": "vector", "eigenvalue_two_I_plus_J": [2.0, 0.0], "shifted_rate": -1.0, "projected_residual": 1e-12,
                                  "original_full_unprojected_residual": 1e-12,
                                  "d_weighted_orthogonality": 1e-12,
                                  "independent_check": {"physical_residual": 1e-12,
                                                         "metric_residual": 1e-12}},
                    "saved_mode": {"file": "first-459.npy", "sha256": "stale"}}
        with self.assertRaises(ValueError):
            module.validate_mode_document(document, "neighbor", "field", "vector", "first")

    def test_sidecar_guard_requires_all_residuals(self):
        document = {"status": "converged", "output_written": True, "phase": "first",
                    "kind": "first", "n": 459, "m": 120, "p": 1377,
                    "q": module.Q, "mu": module.MU, "bias": module.BIAS,
                    "shift": list(module.SHIFT), "aperture_nodes": 4349,
                    "target_residual": module.TARGET,
                    "format": "bressloff-angular-modes-459-v1",
                    "model_family": "bressloff_orientation_hypercolumn",
                    "source_key": "bressloff-2001", "response_grid": "3N",
                    "field_provenance_grid": "5N",
                    "false_claim_flags": {"calibration_claim_allowed": False,
                                           "stability_claim_allowed": False,
                                           "source_figure_claim_allowed": False},
                    "input": {"file": "m120-459.npy", "sha256": "field", "shape": [459, 459, 120], "dtype": "float64"},
                    "warm_start": {"file": "warm.npy", "sha256": "warm", "shape": [459, 459, 96],
                                    "source_n": 459, "source_m": 96},
                    "eigenpair": {"vector_sha256": "vector", "eigenvalue_two_I_plus_J": [2.0, 0.0], "shifted_rate": -1.0, "eigen_residual": 1e-12,
                                  "independent_check": {"physical_residual": 1e-12}}}
        with self.assertRaises(ValueError):
            module.validate_mode_document(document, "first", "field", "vector")

    def test_comparison_matrix_has_four_axes_for_both_modes(self):
        rows = {}
        for n in (279, 459):
            for m in (96, 120):
                for mode in module.MODES:
                    rows[f"{n}-{m}-{mode}"] = row(n, m, -float(n + m), .01)
        result = module.comparison_matrix(rows)
        self.assertEqual(set(result), {"angular_279", "angular_459", "spatial_96", "spatial_120"})
        for values in result.values():
            self.assertEqual(set(values), set(module.MODES))

    def test_finer_denominator_comparison_is_angular(self):
        result = module.refinement_compare(row(459, 96, -1.0, .001),
                                           row(459, 120, -.999, .001))
        self.assertEqual(result["axis"], "angle")
        self.assertAlmostEqual(result["sampled"]["relative"], 0.001001001001001, places=12)

    def test_signed_interaction_and_uncertainty_interval(self):
        result = module.angular_interaction(row(279, 96, -1.0, .01), row(459, 96, -1.2, .01),
                                            row(279, 120, -1.1, .01), row(459, 120, -1.25, .01))
        self.assertAlmostEqual(result["signed"], .05)
        self.assertAlmostEqual(result["interval"][0], .01)
        self.assertAlmostEqual(result["interval"][1], .09)
        self.assertFalse(result["includes_zero"])

    def test_tampered_transfer_is_rejected(self):
        base = module.smoke_reports()["459-96-first"]
        transfer = dict(base["transfer"], m=module.M)
        good = dict(base, m=module.M, transfer=transfer)
        expected = {k: v for k, v in good.items() if k not in ("field", "transfer", "radius")}
        source = good["field"]
        module.verify_transfer(expected, source, good)
        for key in ("integration_radius_only", "transferred_radius", "aperture_vector_bound"):
            for value in (-1.0, transfer[key] + 1e-14):
                bad = dict(good, transfer=dict(transfer, **{key: value}))
                if key == "transferred_radius":
                    bad["radius"] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    module.verify_transfer(expected, source, bad)

    def test_contract_constants(self):
        self.assertEqual((module.N, module.M, module.SOURCE_M, module.ORDER), (459, 120, 96, 4349))
        self.assertEqual(module.BENCHMARK, .001)
        self.assertEqual(module.MODES, ("first", "neighbor"))


if __name__ == "__main__":
    unittest.main()
