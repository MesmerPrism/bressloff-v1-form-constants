"""Cross-check Figure 38 results against the generated reports for 1.25."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path.cwd()
REPORTS = ROOT / "reports"


def load(stem: str) -> dict:
    return json.loads((REPORTS / f"bressloff-{stem}.json").read_text(encoding="utf-8"))


def normalized_sha256(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest().upper()


class Figure38_125Test(unittest.TestCase):
    def test_constrained_x_path_residual_grows_as_x_is_removed(self):
        study = load("constrained-path")
        rows = study["rows"]
        self.assertEqual([row["fraction"] for row in rows], sorted(
            (row["fraction"] for row in rows), reverse=True))
        self.assertLess(max(row["x_error"] for row in rows),
                        max(row["critical_projection_rms"] for row in rows) * 1e-15)
        residuals = [row["unforced_residual_5n"] for row in rows[1:]]
        self.assertTrue(all(a < b for a, b in zip(residuals, residuals[1:])))
        for row in rows[1:]:
            self.assertLess(row["forced_residual_5n"], row["unforced_residual_5n"])

    def test_whole_wave_removal_keeps_nonzero_forcing_on_both_grids(self):
        coarse = load("constrained-wave")
        fine = load("constrained-wave-99")
        for study in (coarse, fine):
            row = study["row"]
            self.assertLess(row["wave_rms"], row["forcing_rms"])
            self.assertGreater(row["forcing_max_abs"], row["forcing_rms"])
            self.assertGreater(min(row["Y"], row["Z"]), row["thresholds"]["Y_Z_lower"])
            self.assertLess(row["f5_minus_g_max_abs"], row["thresholds"]["forcing_match"])
        relative_change = abs(fine["row"]["forcing_max_abs"] - coarse["row"]["forcing_max_abs"])
        self.assertLess(relative_change / fine["row"]["forcing_max_abs"], 1e-3)

    def test_signed_response_forecast_and_cross_grid_direction_agree(self):
        study = load("constrained-response")
        response = study["nonlinear_N99"]["checks"][0]
        forecast = study["forecast"]
        cross = study["cross_grid"]
        self.assertLess(response["forced_residual_max"], response["unforced_full_residual_max"])
        self.assertLess(forecast["realized_lambda_X_5N"], forecast["lambda_X_at_X_zero_N99"])
        self.assertEqual(
            forecast["signed_prediction_error"],
            forecast["realized_lambda_X_5N"] - forecast["lambda_X_at_X_zero_N99"],
        )
        self.assertLess(cross["signed_change_N99_minus_N45"], 0.0)
        self.assertLess(cross["relative_change_on_N99"], 0.0)

    def test_roll_bend_has_negative_x_quadratic_coefficient_on_both_grids(self):
        study = load("roll-bend")
        self.assertEqual({row["n"] for row in study["grids"]}, {19, 25})
        for grid in study["grids"]:
            self.assertLess(grid["quadratic_fit"]["slope_dX_dY2"], 0.0)
            self.assertLess(grid["quadratic_fit"]["x0"], 0.0)
            accepted = [row for row in grid["x_controls"] if row["accepted"]]
            self.assertTrue(accepted)
            self.assertTrue(all(row["X"] < grid["roll_anchor"]["x"] for row in accepted))

    def test_midpoint_extension_reaches_distinct_three_wave_solution(self):
        study = load("midpoint-extension")
        result = study["result"]
        self.assertEqual(result["status"], "converged")
        self.assertEqual(result["iterations"], len(result["residual_history"]))
        self.assertLess(result["residual_7n"], study["first_12_step_comparison"]["historical_terminal_max"])
        self.assertEqual(len(result["triad"]["amplitude_magnitudes"]), 3)
        self.assertTrue(all(value > 0.0 for value in result["triad"]["amplitude_magnitudes"]))
        distances = study["converged_comparison"]
        self.assertGreater(distances["positive"]["lower"], 0.0)
        self.assertGreater(distances["switched"]["lower"], distances["positive"]["lower"])

    def test_midpoint_match_is_an_independent_translation_match(self):
        study = load("midpoint-match")
        comparison = study["comparison"]
        self.assertTrue(comparison["passed"])
        self.assertLess(comparison["relative_l2_distance"], 1e-10)
        self.assertLess(abs(comparison["wrapped_invariant_phase_delta"]), 1e-10)
        self.assertEqual(study["source"]["shape"][:2], study["target"]["shape"][:2])
        self.assertNotEqual(study["source"]["shape"][2], study["target"]["shape"][2])
        self.assertLess(
            abs(study["independent_metrics"]["rms"] - study["target"]["metrics"]["rms"]),
            study["comparison"]["relative_l2_distance"],
        )

    def test_five_point_path_matches_in_both_directions_with_parent_provenance(self):
        study = load("midpoint-segment")
        points = study["matched_gain_comparisons"]
        self.assertEqual(len(points), len(study["parameters"]["gains"]))
        self.assertEqual([p["gain"] for p in points], study["parameters"]["gains"])
        self.assertEqual(study["inputs"]["end_a"]["sha256"], load("midpoint-extension")["field_output"]["sha256"])
        self.assertEqual(study["inputs"]["end_b"]["sha256"], load("midpoint-match")["source"]["sha256"])
        self.assertTrue(all(p["success"] and p["assignment_aligned"] for p in points))
        self.assertLess(max(p["relative_distance"] for p in points), 1e-10)
        for key, direction in (("end_a_trace", "ascending"), ("end_b_trace", "descending")):
            ordered = sorted(study[key], key=lambda row: row["index"])
            self.assertEqual([row["index"] for row in ordered], list(range(5)))
            expected = study["parameters"]["gains"]
            if direction == "descending":
                expected = expected[::-1]
            self.assertEqual([r["gain"] for r in ordered], expected)
            previous = ordered[0]["seed_field_sha256"]
            for row in ordered:
                self.assertEqual(row["direction"], direction)
                self.assertEqual(row["parent_field_sha256"], previous)
                self.assertFalse(any(row["gmres_codes"]))
                self.assertLess(row["translation_gauge_residual"], study["parameters"]["gauge_tolerance"])
                for padding in (3, 5, 7):
                    self.assertLess(row["metrics"][f"independent_residual_{padding}n"],
                                    study["parameters"]["residual_tolerance"])
                previous = row["field_sha256"]
        self.assertTrue(study["claims"]["consistency"])
        self.assertEqual(study["claims"]["continuity"], False)

    def test_midpoint_directions_bind_to_the_same_ten_fields(self):
        study = load("midpoint-geometry")
        segment = load("midpoint-segment")
        digest = normalized_sha256(REPORTS / "bressloff-midpoint-segment.json")
        self.assertEqual(study["segment_report"]["sha256_lf_normalized"].upper(), digest)
        self.assertFalse(study["continuity_claim_allowed"])
        data = study["analysis"]
        self.assertEqual(len(data["input_metadata"]), 10)
        for side, key in (("ascending", "end_a_trace"), ("descending", "end_b_trace")):
            for row in segment[key]:
                field = data["input_metadata"][f"{side}-{row['index']:02d}.npy"]
                self.assertEqual(field["field_sha256"], row["field_sha256"])
                self.assertEqual(field["gain"], row["gain"])
            turns = data["adjacent_turning_angles"][side]
            self.assertEqual(len(turns), 3)
            for turn in turns:
                self.assertTrue(0.30 < turn["angle_degrees"] < 0.33)
        directions = data["normalized_secant_agreement"]
        self.assertEqual(len(directions), 4)
        self.assertLess(max(v["relative_difference"] for v in directions), 1.3e-12)

    def test_midpoint_derivative_contains_shape_change_in_both_runs(self):
        data = load("midpoint-geometry")["analysis"]
        steps = data["center_finite_difference_step_sensitivity"]
        shape = data["center_shape_step_sensitivity"]
        self.assertEqual([x["direction"] for x in steps], ["ascending", "descending"])
        self.assertEqual(len(shape), len(steps))
        for row, component in zip(steps, shape):
            self.assertEqual(row["direction"], component["direction"])
            self.assertAlmostEqual(row["fine_delta_gain"] * 2, row["coarse_delta_gain"])
            self.assertLess(row["relative_difference"], 1e-3)
            fraction = component["fine_shape_only_norm"] / row["norm_left"]
            self.assertTrue(0.134 < fraction < 0.135)

    def test_projection_cost_fits_relative_estimate_until_budget_fails(self):
        study = load("translation-alignment")
        relative = load("translation-relative")
        inputs = study["source_controls"]["expected_input_lf_normalized_sha256"]
        for key in ("rank", "relative"):
            path = REPORTS / f"bressloff-translation-{key}.json"
            self.assertEqual(inputs[key], normalized_sha256(path))
        self.assertEqual([row["n"] for row in study["rows"]], [21, 27, 33])
        for row, original in zip(study["rows"], relative["rows"]):
            self.assertEqual(row["n"], original["n"])
            threshold = row["budget_transition"]
            self.assertTrue(5e-12 < threshold["boundary_lower_pass"]
                            < threshold["boundary_upper_fail"] < 5e-10)
            for case in row["alignments"].values():
                self.assertTrue(case["budget_pass"])
                self.assertLess(case["E_prime"], relative["E"])
                self.assertLess(case["d_prime"], relative["d"])
                self.assertLess(case["ritz_prime"], original["conversion"]["g4"] - relative["E"])
            failed = row["negative_control_B_5e-10"]
            self.assertFalse(failed["budget_pass"])
            self.assertGreater(failed["d_prime"], relative["d"])

    def test_transfer_after_newton_correction_covers_contiguous_annulus(self):
        study = load("translation-transfer")
        self.assertTrue(study["source_validation"]["field"]["exact_inversion_even"])
        change = study["operator_change"]["delta_h_bound"]
        rows = {(r["a"], r["b"]): r for r in study["rows"]}
        cuts = (0.0105, 0.012, 0.014, 0.015, 0.016)
        wide = rows[cuts[0], cuts[-1]]
        bins = [rows[a, b] for a, b in zip(cuts, cuts[1:])]
        for r in [wide] + bins:
            before = r["ordinary_lower_before_transfer"]
            after = r["ordinary_lower_after_transfer"]
            self.assertTrue(r["transfer_passes"])
            self.assertGreater(after, 0)
            self.assertAlmostEqual(before - change, after, delta=1e-20)
            self.assertGreater(r["graph_lift_h"], r["b"] * r["w"])
        self.assertGreater(min(r["ordinary_lower_after_transfer"] for r in bins),
                           wide["ordinary_lower_after_transfer"])

    def test_quartic_residual_estimate_binds_all_five_nodes(self):
        study = load("midpoint-tube")
        trace = load("midpoint-segment")["end_a_trace"]
        binding = study["pinned_segment_report"]
        self.assertEqual(normalized_sha256(ROOT / binding["path"]), binding["sha256"].upper())
        self.assertEqual([x["metadata"] for x in study["inputs"]], trace)
        self.assertFalse(study["connection_claim_allowed"])
        self.assertFalse(study["existence_claim_allowed"])
        limits = study["bound"]
        worst = max(r["residual_rms"] for r in study["nodal_residuals_3N"])
        estimate = 21/8 * worst + 24/5 * limits["F5_rms_bound"] / 120
        self.assertAlmostEqual(limits["interpolation_rms_upper"], estimate, delta=1e-20)
        self.assertLess(estimate, 5.16e-9)
        half = study["half_step_residuals_3N"]
        self.assertEqual([r["t"] for r in half], [-1.5, -0.5, 0.5, 1.5])
        self.assertLess(max(r["residual_rms"] for r in half), estimate)

    def test_stationary_field_change_partitions_and_projection(self):
        study = load("spatial-field-shell")
        for row in study["pairs"].values():
            total = row["common_drift_squared"] + row["added_shell_squared"]
            self.assertAlmostEqual(total, row["wide_drift_squared"], delta=1e-19)
            self.assertAlmostEqual((total / row["finer_field_squared"])**0.5,
                                   row["relative_to_finer"], delta=1e-16)
            self.assertTrue(0.77 < row["added_shell_squared"]/total < 0.78)
        p = study["successive_projection"]
        wide = p["first_423_band_squared"] + p["second_423_band_squared"] + 2*p["inner_product"]
        self.assertAlmostEqual(wide, study["pairs"]["423_to_495"]["common_drift_squared"],
                               delta=1e-19)
        self.assertTrue(0.96 < p["angle_cosine"] < 0.97)

    def test_common_center_and_midpoint_translation_defects(self):
        study = load("midpoint-parity")
        trace = load("midpoint-segment")["end_a_trace"]
        rows = study["samples"]
        self.assertEqual([x["t"] for x in rows], [i / 2 for i in range(-4, 5)])
        self.assertEqual([x["field_sha256"] for x in rows[::2]],
                         [x["field_sha256"] for x in trace])
        center = study["common_shift"]
        self.assertEqual(center["shift"], [center["p"] + center["q"], -center["p"]])
        for row in rows:
            self.assertLess(row["parity_shifted"]["odd_relative_l2"], 5e-15)
            self.assertLess(max(row["translation_tangent_even_leakage"]), 1.3e-14)
            self.assertLess(row["translation_commutator_3N"]["max_abs"], 5e-16)

    def test_corrected_inner_bins_join_outer_interval(self):
        inner = load("translation-inner-transfer")
        bins = inner["bins"]
        endpoints = [0.0023, 0.003, 0.004, 0.006, 0.0105]
        self.assertEqual([(r["a"], r["b"]) for r in bins],
                         list(zip(endpoints, endpoints[1:])))
        self.assertTrue(all(r["ordinary_lower_after_transfer"] > 0 for r in bins))
        wide, outer = inner["fixed_intervals"]
        self.assertFalse(wide["transfer_passes"])
        self.assertEqual(outer["a"], bins[-1]["b"])
        self.assertTrue(outer["transfer_passes"])
        self.assertEqual([r["transfer_passes"] for r in inner["threshold_samples"]["samples"]],
                         [False, True])

    def test_refinement_changes_are_below_reported_comparison_threshold(self):
        study = load("midpoint-refinement")
        self.assertEqual(study["status"], "complete")
        self.assertEqual(len(study["cases"]), 2)
        changes = []
        for case in study["cases"]:
            self.assertEqual(case["status"], "accepted")
            changes.append(case["metrics"]["relative_correction_l2"])
            self.assertTrue(case["metrics"]["sensitivity_le_0_1_percent"])
        self.assertNotEqual(study["cases"][0]["grid"], study["cases"][1]["grid"])
        self.assertTrue(all(0.0 < change <= 0.001 for change in changes))

    def test_translation_rank_three_uses_ordinary_four_mode_eigensolve(self):
        study = load("translation-rank")
        self.assertEqual(study["eigensolve"]["matrix_kind"], "ordinary real H")
        self.assertFalse(study["eigensolve"]["generalized"])
        cases = study["cases"]
        self.assertEqual([case["ordinal"] for case in cases], [1, 2, 3])
        for case in cases:
            eigenvalues = case["ritz_values_first_four"]
            self.assertEqual(len(eigenvalues), study["eigensolve"]["k"])
            self.assertLess(abs(eigenvalues[0]), eigenvalues[2])
            self.assertLess(abs(eigenvalues[1]), eigenvalues[2])
            self.assertGreater(eigenvalues[2], 0.0)

    def test_normalized_input_hashes_match_project_relative_reports(self):
        study = load("translation-moment")
        checks = [check["normalized_lf_sha256"].upper() for check in study["source_checks"]]
        relative = load("translation-relative")
        self.assertEqual(len(checks), 3)
        self.assertEqual(len(relative["rows"]), 3)
        for key in ("rank", "moment"):
            digest = normalized_sha256(REPORTS / f"bressloff-translation-{key}.json")
            self.assertEqual(relative[f"{key}_verification"]["normalized_sha256"], digest)
        for row, expected in zip(relative["rows"], checks):
            self.assertEqual(row["files"]["translation_normalized_sha256"], expected)
        self.assertEqual(relative["moment_verification"]["scale"], study["scale"])

    def test_aperture_bound_and_combined_radius_have_passing_endpoint(self):
        moment = load("translation-moment")
        self.assertLess(moment["normalization"]["exact_gauss_bound"], moment["normalization"]["conservative_bound"])
        self.assertEqual(moment["common_rounded_conditional_radius"],
                         moment["results"][0]["endpoint"]["rounded"])
        for result in moment["results"]:
            self.assertTrue(result["common_rounded_row"]["positive"])
            self.assertFalse(result["endpoint"]["next_row"]["positive"])
            self.assertGreater(result["endpoint"]["next_row"]["b"], result["endpoint"]["rounded"])
        relative = load("translation-relative")
        diagnostics = relative["radius_diagnostics"]
        self.assertGreater(diagnostics["relative_plus_moment"]["floor_radius"],
                           diagnostics["relative_only"]["floor_radius"])
        for variant in ("relative_only", "relative_plus_moment"):
            limit = diagnostics[variant]
            self.assertTrue(limit["next_quantum_fails"])
            self.assertLessEqual(limit["floor_radius"], limit["lo"])
            self.assertLess(limit["hi"], limit["floor_radius"] + 1e-9)
        for fixed in diagnostics["fixed_radii"]:
            self.assertEqual([case["n"] for case in fixed["cases"]], [21, 27, 33])
            for case in fixed["cases"]:
                q = case["relative_plus_moment"]
                self.assertGreater(q["coefficient"], 0.0)
                self.assertLess(q["rho"], 1.0)
                self.assertAlmostEqual(q["coefficient"], q["base"] - q["weighted_E"]**2/(1-q["rho"]), delta=1e-15)


if __name__ == "__main__":
    unittest.main()
