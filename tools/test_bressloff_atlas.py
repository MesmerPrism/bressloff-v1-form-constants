import base64
import hashlib
import posixpath
import json
import re
import unittest

from bressloff_release import (bundle, ROOT, STUDIES, NEW_114_STUDIES,
                               missing_required_files, sources, required_114_files,
                               NEW_122_STUDIES)


def load(stem):
    return json.loads((ROOT/"reports"/f"bressloff-{stem}.json").read_bytes())


class AtlasTest(unittest.TestCase):
    def test_117_matched_continuations(self):
        import bressloff_branch_tangents as branch
        import hashlib
        progression = load("branch-tangents")
        start = load("matched-forward")["last_match"]
        self.assertEqual(progression["start_gain"],start["gain"])
        seeds = progression["input_hashes"]
        self.assertEqual(seeds["reverse_last"],start["reverse_sha256"])
        self.assertEqual(seeds["reverse_endpoint"],load("matched-extension")["saved_endpoint"]["sha256"])
        for i,k in ((45,"penultimate"),(46,"endpoint")):
            prior = load("switched-forward")["retained"][k]
            self.assertEqual(seeds[f"switched_step_{i}"],prior["sha256"])
            self.assertIn(prior["path"],progression["reproducible_cli"])
        self.assertEqual(len(progression["rows"]),5)
        previous_gain = progression["start_gain"]
        previous_upper = start["orbit_distance_1024"]["global_upper"]
        for row,fields in zip(progression["rows"],progression["retained"],strict=True):
            self.assertTrue(branch.accepted(row))
            self.assertEqual(row["attained_gain"],fields["gain"])
            self.assertGreater(fields["gain"],previous_gain)
            self.assertGreater(row["switched_tangent_gain"],0.)
            interval = row["orbit_distance_1024"]
            self.assertGreater(interval["global_lower"],previous_upper)
            self.assertLessEqual(interval["global_lower"],interval["global_upper"])
            previous_gain,previous_upper = fields["gain"],interval["global_upper"]
        self.assertGreater(previous_gain,progression["target_gain"])
        modes = load("secondary-modes")["states"]
        self.assertEqual(len(modes),4)
        endpoint = modes[-1]
        self.assertEqual(endpoint["gain"],previous_gain)
        self.assertEqual(endpoint["field"]["sha256"],fields["switched"]["sha256"])
        src = ROOT/endpoint["branch_report"]["path"]
        self.assertEqual(src, ROOT/"reports/bressloff-branch-tangents.json")
        raw = src.read_bytes()
        self.assertIn(endpoint["branch_report"]["sha256"],
                      {hashlib.sha256(raw.replace(b"\r\n",b"\n").replace(b"\n",sep)).hexdigest()
                       for sep in (b"\r\n",b"\n")})
        for r in modes:
            for factor in (3,5):
                s = r[f"spectrum_{factor}n"]
                returned = s["returned_modes"]
                self.assertEqual(len(returned),8)
                self.assertEqual(sum(m["translation_overlap_squared"]>.99 for m in returned),2)
                self.assertEqual(sum(m["rate"]>1e-5 for m in returned),2)
                self.assertLess(s["closest_to_zero_nontranslation"]["rate"],-2e-4)
                self.assertLess(max(m["slope_metric_residual"] for m in returned),1e-10)

    def test_117_low_gain_matches(self):
        p = load("positive-match")
        self.assertEqual(len(p["rows"]),4)
        for r in p["rows"]:
            self.assertEqual(r["n31"]["gain"],r["switched_gain"])
            a,b = r["orbit_distance_512_positive_reference"],r["n31"]["orbit_distance_512"]
            for key in ("global_lower","global_upper"):
                self.assertAlmostEqual(a[key],b[key],places=6)
        self.assertGreaterEqual(len(p["midpoints"]),2)
        for r in p["midpoints"]:
            self.assertEqual(r["target_gain_arithmetic_midpoint"],sum(r["gain_pair"])/2)
            self.assertGreater(r["orbit_distance_1024"]["global_lower"],.42)

        quarter = p["quarter"]
        self.assertTrue(all(quarter["branch_guards"].values()))
        gain = (p["rows"][1]["switched_gain"]+3*p["rows"][2]["switched_gain"])/4
        self.assertEqual(quarter["target_gain_arithmetic_quarter"],gain)
        upper = quarter["orbit_distance_1024"]["global_upper"]
        for entry in [p["midpoints"][0],p["rows"][2]["n31"]]:
            self.assertLess(upper,entry["orbit_distance_1024"]["global_lower"])

    def test_117_independent_convolutions(self):
        frozen = {r["n"]:r for r in load("omitted-modes")["rows"]}
        tail = load("tail-convolution")
        self.assertEqual(sorted(r["n"] for r in tail["rows"]),[243,279])
        for r in tail["rows"]:
            src = frozen[r["n"]]
            self.assertEqual(r["field"]["sha256"],src["field_sha256"])
            self.assertEqual(r["vector"]["sha256"],src["vector_sha256"])
            self.assertEqual(r["p"],8*r["n"]+1)
            for k in ["high","first"]:
                self.assertLess(r["comparison"][k+"_absolute_difference"],1e-14)
                self.assertTrue(r["comparison"][k+"_within_combined_allowance"])

    def test_117_response_plane_and_fixed_field(self):
        first = load("angular-polish")["runs"]
        mixed = load("mixed-plane")
        for r in mixed["rows"]:
            ref = first[str(r["n"])]
            self.assertEqual(r["vector_sha256"][0],ref["vector_sha256"])
            self.assertEqual(r["field_sha256"],ref["field_sha256"])
            self.assertEqual(r["metric_residuals"][0],ref["metric_residual"])
            self.assertEqual(r["rates"][0],ref["rate"])
            self.assertGreater(r["generalized_lower"],3.6e-7)
            self.assertLess(r["generalized_lower"],-ref["rate"])
            self.assertGreater(r["high_margin"]["min"],0.)
        study = load("frozen-transfer")
        self.assertEqual(mixed["shift"],study["shift"])
        rows = study["rows"]
        a,b,c,d = [rows[k] for k in sorted(rows)]
        self.assertEqual(a["denominator"],b["denominator"])
        self.assertAlmostEqual(a["quotient"],first["243"]["rate"],delta=1e-13)
        self.assertGreater(b["quotient"],1e-6)
        self.assertLess(c["quotient"],-1e-5)
        self.assertAlmostEqual(d["quotient"],first["279"]["rate"],delta=1e-13)

    def test_117_corrected_fields(self):
        field = load("spatial-field")
        check = load("field-recheck")
        self.assertEqual(field["input_sha256"],load("angular-polish")["runs"]["279"]["field_sha256"])
        self.assertEqual(field["output_sha256"],check["inputs"]["315"]["sha256"])
        self.assertLessEqual(field["fresh_map_validation"]["max"],1e-12)
        self.assertEqual(field["nonlinear_calls"],len(field["rows"]))
        self.assertTrue(all(r["accepted"] and r["history"]<=6 for r in field["rows"]))
        self.assertEqual(check["status"],"verified_N279_and_N315")
        for n in (279,315):
            lifted,corrected,finer = [r for r in check["rows"] if r["n"]==n]
            for r in (lifted,corrected,finer):
                self.assertLess(r["imaginary_leakage_max"],1.e-12)
                self.assertTrue(r["finite"])
            self.assertEqual(lifted["response_grid"],3*n)
            self.assertGreater(lifted["residual_max_abs"],2.e-4)
            self.assertEqual(corrected["response_grid"],3*n)
            self.assertEqual(finer["response_grid"],5*n)
            for row in (corrected,finer):
                self.assertLess(row["residual_max_abs"],1.e-12)
        self.assertLess(check["field_drifts"]["N279_to_N315"]["relative_rms"],.00019)

    def test_117_refined_weak_pair(self):
        from bressloff_rate_budget import differences
        pair = load("spatial-pair")
        self.assertEqual(pair["status"],"assembled")
        self.assertFalse(pair["stability_claim_allowed"])
        field = load("spatial-field")
        old = load("angular-polish")["runs"]["279"]
        slow = pair["first"]["eigenpair"]
        other = pair["neighbor"]["eigenpair"]
        self.assertLess(other["shifted_rate"],slow["shifted_rate"])
        self.assertLess(slow["shifted_rate"],0.)
        for k in ("first","neighbor"):
            r = pair[k]
            self.assertEqual(r["input"]["sha256"],field["output_sha256"])
            self.assertEqual(r["aperture_nodes"],field["aperture_nodes"])
            self.assertTrue(r["output_written"])
            for residual in ("physical_residual","metric_residual"):
                self.assertLess(r["eigenpair"]["independent_check"][residual],1.e-11)
            self.assertGreater(pair["overlaps"][k+"_279_to_315"],.99)
        metric = slow["independent_check"]["metric_residual"]
        delta = differences(old["rate"],slow["shifted_rate"],old["metric_residual"],metric)
        self.assertEqual(pair["relative_rate_differences"]["first_279_to_315"],delta)
        self.assertEqual(delta["classification"],"above")
        transfer = pair["continuous_integrals"]
        self.assertEqual(transfer["original_metric_residual"],metric)
        self.assertGreater(transfer["transferred_radius"],metric)
        self.assertEqual(transfer["comparison"],differences(
            old["rate"],slow["shifted_rate"],transfer["reference_radius"],transfer["transferred_radius"]))
        self.assertGreater(transfer["comparison"]["relative_interval"][0],.001)

    def test_117_neighbor_budget_denominator(self):
        from bressloff_rate_budget import differences
        old = load("angular-neighbor-fine")["eigenpair"]
        fine = load("spatial-pair")["neighbor"]["eigenpair"]
        study = load("neighbor-budget")
        self.assertEqual(study["status"],"converged")
        self.assertTrue(study["output_written"])
        self.assertEqual(study["warm_start"]["sha256"],old["vector_sha256"])
        self.assertEqual(study["reference_315"]["vector_sha256"],fine["vector_sha256"])
        self.assertGreater(study["overlap_with_n315"],.99)
        refined = study["eigenpair"]
        for pair,label in [(old,"raw_1_16_comparison"),(refined,"comparison")]:
            result = differences(pair["shifted_rate"],fine["shifted_rate"],
                                 pair["independent_check"]["metric_residual"],
                                 fine["independent_check"]["metric_residual"])
            self.assertEqual(study[label],result)
        self.assertLess(refined["independent_check"]["metric_residual"],1.e-11)
        self.assertEqual(study["raw_1_16_comparison"]["classification"],"unresolved")

    def test_118_branch_evidence(self):
        data = load("branch-minimum")
        selected = data["rows"]+data["refinement"]["rows"]
        by_gain = {r["gain"]:r for r in selected}
        self.assertEqual(len(by_gain),8)
        self.assertEqual([r["n"] for r in load("orbit-bounds")["rows"]],[37,45])
        for grid in load("orbit-bounds")["rows"]:
            self.assertEqual(grid["best_gain"],.01032)
            self.assertEqual([v["gain"] for v in grid["samples"]],sorted(by_gain))
            self.assertGreater(grid["margin_to_other_samples"],6.84e-8)
            for sample in grid["samples"]:
                point = by_gain[sample["gain"]]["n"+str(grid["n"])]
                self.assertTrue(all(point["guards"].values()))
                self.assertEqual(len(sample["correlations"]),12)
                self.assertLessEqual(sample["lower"],sample["upper"])
                self.assertGreater(sample["lower"],.42816)
                self.assertLess(sample["upper"]-sample["lower"],1e-9)
                self.assertLessEqual(sample["lower"],point["orbit_distance_1024"]["global_upper"]+1e-12)
                self.assertGreaterEqual(sample["upper"],point["orbit_distance_1024"]["global_lower"]-1e-12)
                for side in ("positive","switched"):
                    self.assertEqual(sample["hashes"][side],point["fields"][side]["sha256"])
                    self.assertLess(point[side]["independent_residual_5n"],1.3e-14)
        tangent = load("orbit-tangent")
        bracket = tangent["derivative_sign_bracket"]
        self.assertTrue(bracket["tie_derivatives_agree"])
        self.assertLess(.01030,bracket["secant_interpolant_root"])
        self.assertGreater(.01034,bracket["secant_interpolant_root"])
        self.assertEqual([r["grid"] for r in tangent["refinements"]],["N37 M48","N45 M48"])
        for study in [tangent]+tangent["refinements"]:
            for point in study["tangent_checks"]:
                self.assertTrue(point["ties_agree"])
                self.assertLessEqual(point["tie_derivative_range"],1e-8)
                for key in ["envelope_derivative","scalar_central_fd_upper"]:
                    self.assertGreater(point[key]*(1 if point["gain"]==.01034 else -1),0)
                if study is not tangent:
                    self.assertLess(abs(point["orbit_bounds_comparison"]["restart_minus_reference_upper"]),5e-12)
        check = tangent["refinements"][1]["proposed_root_test"]
        self.assertEqual(check["gain"],bracket["secant_interpolant_root"])
        self.assertGreater(check["derivative"]["envelope_derivative"],0.)
        self.assertGreater(check["derivative"]["scalar_central_fd_upper"],0.)
        self.assertTrue(check["derivative"]["ties_agree"])

    def test_118_paired_budgets(self):
        import bressloff_refinement_budget as b
        data = load("refinement-budget")
        self.assertEqual(data,b.assemble(data["rows"]))
        self.assertFalse(data["stability_claim_allowed"])
        self.assertEqual(data["benchmark"],.001)
        for key,source in (("120","angular-120"),("351","spatial-351")):
            field = load(source)
            self.assertLess(field["fresh_map_validation"]["max"],1.e-12)
            for mode in ("first","neighbor"):
                endpoint = data["rows"][key+"-"+mode]
                self.assertEqual(endpoint["field_sha256"],field["output_sha256"])
                self.assertLess(endpoint["rate"]+endpoint["radius"],0.)
        m120 = load("angular-120")
        self.assertLess(m120["five_n_check"]["fresh_map_validation"]["max"],1.e-12)
        self.assertEqual(m120["input"]["sha256"],data["rows"]["243-first"]["field_sha256"])
        n243 = load("neighbor-243")
        self.assertEqual(n243["aperture_nodes"],2273)
        self.assertLess(n243["eigenpair"]["check_2617"]["metric_residual"],1.e-11)
        m_pair = load("angular-modes-120")
        self.assertEqual(m_pair["warm_start"]["sha256"],data["rows"]["243-first"]["vector_sha256"])
        self.assertEqual(m_pair["neighbor"]["warm_start_sha256"],n243["eigenpair"]["vector_sha256"])
        for axis,pair in (("angular",m_pair),("spatial",load("spatial-modes-351"))):
            for key in ("q","mu","bias","shift"):
                self.assertEqual(data[key],pair[key])
            for mode in ("first","neighbor"):
                e = pair[mode]["eigenpair"]
                self.assertLess(e["independent_check"]["metric_residual"],1.e-11)
                self.assertLess(e["independent_check"]["physical_residual"],1.e-11)
                if mode=="neighbor":
                    self.assertLess(e["original_full_unprojected_residual"],1.e-11)
                    self.assertLess(e["projected_residual"],1.e-11)
                if axis=="angular":
                    self.assertEqual(pair[mode]["comparison_to_m96"],data["comparisons"][axis][mode]["sampled"])
                    self.assertEqual(pair[mode]["input_sha256"],m120["output_sha256"])
                    self.assertEqual(data["comparisons"][axis][mode]["integrated"]["classification"],"below")
                else:
                    self.assertEqual(pair[mode]["warm_start"]["sha256"],data["rows"]["315-"+mode]["vector_sha256"])
        self.assertEqual(len(m120["rows"]),m120["accepted_steps"])
        self.assertTrue(all(a["rms"]>b["rms"] for a,b in zip(
            [m120["initial_drift"]]+m120["rows"],m120["rows"])))

    def test_119_low_gain_and_control(self):
        d = load("branch-angular")
        self.assertEqual(len(d["rows"]),18)
        self.assertTrue(d["all_six_resolutions_disjoint"])
        seeds = {row["gain"]:row for row in load("branch-minimum")["refinement"]["rows"]}
        control = d["fixed_parameters"]["rows"]
        self.assertEqual(len(control),3)
        for row in d["rows"]+control:
            self.assertTrue(all(row["guards"].values()))
            self.assertTrue(.42816 < row["distance"]["lower"] <= row["distance"]["upper"] < .42817)
            for side in ("positive","switched"):
                self.assertEqual(row["seed_hashes"][side],seeds[row["gain"]]["n"+str(row["n"])]["fields"][side])
                self.assertLess(row[side]["independent_residual_5n"],1.e-12)
                self.assertEqual(row["fields"][side]["shape"],[row["n"],row["n"],row["m"]])
        for row in control:
            ref, = (r for r in d["rows"] if (r["n"],r["m"],r["gain"])==(45,48,row["gain"]))
            self.assertEqual(row["fixed_q"],ref["critical_q"])
            self.assertAlmostEqual(row["corrector_mu_check"],ref["mu"],places=14)
            self.assertLess(abs(row["switched"]["product_phase"]-ref["switched"]["product_phase"]),1.e-10)

    def test_119_shift_cover(self):
        import bressloff_shift_count as c
        d = load("shift-count")
        self.assertEqual(d["dimension_limit"],4480)
        self.assertTrue(d["joint_proof"]["exact"])
        self.assertEqual(d["dimension_limit"],d["witness_dimension"])
        for check in d["triangle_checks"]:
            self.assertEqual(check["upper"],4480)
            self.assertEqual(sum(check["strict_counts"]),4480)
        self.assertEqual(d["triangle_checks"][1]["q_fraction"],list(load("cross-budget")["q"].as_integer_ratio()))
        p,q,n = d["common_witness_shift_over_denominator"]
        self.assertEqual(sum(c.joint_count((p,q),n).values()),4480)

    def test_119_higher_gain_spectra(self):
        d = load("branch-crossing")
        mid = d["midpoint"]["correction"]
        self.assertTrue(mid["accepted"])
        self.assertTrue(.64150 < mid["d6_distance_bounds"]["lower"] <= mid["d6_distance_bounds"]["upper"] < .64151)
        self.assertTrue(d["rank_tracking"]["rank_5_or_6_switch_detected"])
        for row in d["states"]:
            spec = row["spectrum"]
            self.assertEqual(sorted(spec["tracked_mode_assignment"]),list(range(8)))
            for cosines in spec["mode_overlap_to_first_endpoint_5n_euclidean_cosine"]:
                self.assertTrue(all(0 <= v <= 1.+1.e-12 for v in cosines))
            entries = spec["spectrum_5n"]["returned_modes"]
            self.assertEqual(sum(e["translation_subspace_overlap_squared"]>.99 for e in entries),2)
            self.assertEqual(sum(e["rate"]>1e-6 for e in entries),2)
            self.assertLess(max(e["slope_metric_residual"] for e in entries),1.e-10)

    def test_119_pair_rotation(self):
        import hashlib
        pair, mid = load("pair-rotation"), load("branch-crossing")
        for study in (pair,mid):
            p = study["source_provenance"]
            from pathlib import Path
            src = Path(__file__).resolve().parents[1] / p["branch_report"]
            self.assertEqual(p["branch_report_sha256_lf"],
                             hashlib.sha256(src.read_bytes().replace(b"\r\n",b"\n")).hexdigest())
        self.assertEqual(pair["start"]["field"]["sha256"],mid["midpoint"]["correction"]["switched_field"]["sha256"])
        self.assertTrue(pair["start"]["midpoint_5n_recomputed_rate_match"])
        self.assertEqual(len(pair["states"]),4)
        for row in pair["states"]:
            checks = row["correction"]["checks"]
            self.assertLess(checks["residual_5n_corrector"],1.5e-12)
            self.assertLess(checks["residual_7n_independent"],1.5e-12)
            fit = row["comparison"]
            self.assertLess(max(fit["rates"]),-.001)
            self.assertGreater(fit["absolute_rate_gap"],2e-5)
            self.assertLess(max(fit["subspace_principal_angles"]["angles_radians"]),.0425)
            self.assertEqual(fit["zero_rate_check"],"no_zero_rate_evidence")

    def test_120_snapshot_contents(self):
        import bressloff_release as release
        import posixpath
        archive = sources()
        for path in release.required_120_files():
            self.assertIn(path, archive)
            self.assertNotRegex(archive[path],rb"(?i)(?:[A-Z]:[\\/](?:Users|Work)|/Users/\w|/home/\w)")
        overview = archive["docs/BRESSLOFF_FIGURE38_120.md"].decode()
        for name in release.NEW_120_STUDIES:
            row = load(name)
            self.assertEqual(row["model_family"],"bressloff_orientation_hypercolumn")
            self.assertEqual(row["source_key"],"bressloff-2001")
            for key in ("calibration_claim_allowed","stability_claim_allowed"):
                self.assertIs(row[key],False)
            for key in ("public_claim_level","rights_status","implementation_status","reproducible_cli"):
                self.assertTrue(row[key])
            self.assertNotRegex(row["implementation_status"],r"pending|placeholder|running|preparation")
            self.assertIn("BRESSLOFF_"+name.replace("-","_").upper()+".md",overview)
        for href in re.findall(r"\]\(([^)]+)\)",overview):
            if not href.startswith(("https://","#")):
                self.assertIn(posixpath.normpath("docs/"+href.split("#")[0]),archive)

    def _load_121(self, *stems):
        return [load(stem) for stem in stems]

    def test_121_current_release_name_and_study_contract(self):
        import bressloff_release as release
        self.assertEqual(release.NEW_121_STUDIES, (
            "fold-refinement", "fold-angular", "fold-normal-form", "schur-gap",
            "schur-patch", "schur-window", "window-refinement", "gap-scan",
            "spatial-backtest", "forecast-score"))

    def test_124_schur_product_matches_dense_and_direct_actions(self):
        pilot = load("schur-fft")
        dense, physical = (pilot["diagnostics"][k] for k in ("N27", "N33"))
        self.assertEqual(pilot["sources"]["N27"]["sha256"], load("schur-27")["source"]["sha256"])
        self.assertEqual((dense["aperture_nodes"], physical["aperture_nodes"]), (242, 297))
        for grid in dense, physical:
            self.assertEqual([x["column"] for x in grid["columns"]], list(range(4)))
            for row in grid["columns"]:
                self.assertGreaterEqual(row["relative_residual"], 0)
                self.assertLess(row["relative_residual"], 1e-11)
        for errors in (dense["installed_dense_H_vs_fft_relative_errors"],
                       dense["installed_dense_schur_column_relative_errors"],
                       physical["fft_vs_direct_5n_relative_errors"]):
            self.assertGreaterEqual(len(errors), 3)
            self.assertGreaterEqual(min(errors), 0)
            self.assertLess(max(errors), 1e-13)
        self.assertEqual(len(physical["direct_5n_checks"]), 4)
        for check in physical["direct_5n_checks"]:
            norm = physical["columns"][check["column"]]["schur_norm"]
            self.assertAlmostEqual(check["direct_schur_norm"], norm, places=12)
            self.assertLess(check["direct_vs_fft_H_relative_error"], 1e-13)
        partners = physical["inversion_partner_checks"]
        self.assertEqual([(t["left"], t["right"]) for t in partners], [(2, 64), (3, 65)])
        self.assertTrue(all(t["verified"] and t["best_sign"] == 1 for t in partners))

    def test_124_positive_arm_growth_matches_across_grids(self):
        d = load("positive-even-bridge")
        states = d["states"]
        source = load("positive-odd-extension")["states"] + load("positive-odd-refined")["states"][:4]
        self.assertEqual(len(states), 10)
        self.assertEqual([s["gain"] for s in states], [s["target_excess_gain"] for s in source])
        for row, prior in zip(states, source):
            self.assertTrue(row["accepted_controls"] and row["positive_phase"] and row["x_gt_y"])
            self.assertEqual(row["source"]["sha256"], prior["input"]["sha256"])
            self.assertGreater(row["modes"][0]["rate"], 0)
            self.assertLess(row["modes"][0]["exchange_correlation"], -0.99)
            self.assertLess(row["modes"][0]["independent_jacobian_residual_5n"], 1e-10)
            for key in ("3", "5"):
                self.assertLessEqual(max(row["residuals"][key].values()), 1e-12)
        for group, length in (("n45", 5), ("n63", 3)):
            self.assertEqual(len(d["brackets"][group]), length)
            for pair in d["brackets"][group]:
                self.assertGreater(pair["overlaps"][0], 0.9969)
                self.assertEqual(pair["permutation"][0], 0)
        self.assertLess(d["brackets"]["n45"][1]["overlaps"][1], 1e-6)
        spatial, sampling = d["comparisons"]
        self.assertGreater(spatial["mode_overlap"]["overlaps"][0], 0.9999)
        self.assertGreater(sampling["mode_overlap_3n_to_5n"]["overlaps"][0], 0.9999)
        self.assertLess(abs(sampling["rate_difference"]), 1e-10)

    def test_124_even_growth_and_decaying_pair_are_distinct(self):
        d = load("even-bandwidth")
        coarser = load("even-cluster")["states"]
        self.assertEqual(len(d["cross_grid_comparison"]), 3)
        self.assertEqual([x["gain"] for x in d["states_N81"]], [0.09, 0.095, 0.1])
        passed = []
        for i, comparison in enumerate(d["cross_grid_comparison"]):
            fine, coarse = d["states_N81"][i], d["states_N63"][i]
            self.assertEqual(coarse["source"]["sha256"], coarser[i]["source"]["sha256"])
            self.assertEqual(comparison["permutation"], [0, 2, 1, 3] if i == 0 else [0, 1, 2, 3])
            self.assertFalse(any(comparison["ambiguous"]))
            self.assertGreater(min(comparison["overlaps"]), 0.9)
            for row in (fine, coarse):
                self.assertTrue(row["accepted_controls"])
                self.assertTrue(row["phase_check"]["positive_phase"] and row["phase_check"]["x_gt_y"])
                self.assertEqual(len(row["modes"]), 4)
                self.assertGreater(row["modes"][0]["rate"], 0)
                self.assertTrue(all(m["rate"] < 0 for m in row["modes"][1:]))
                for mode in row["modes"]:
                    self.assertLess(mode["full_retained_jacobian_residual_5N"], 1e-10)
                    self.assertLess(mode["analytic_7N_projected_retained_residual"], 1e-10)
            for j, drift in enumerate(comparison["rate_drifts"]):
                k = comparison["permutation"][j]
                x, y = fine["modes"][j]["rate"], coarse["modes"][k]["rate"]
                self.assertAlmostEqual(y, coarser[i]["modes"][k]["rate"], places=11)
                rel = abs(y - x) / abs(x)
                self.assertAlmostEqual(rel, drift["relative_rate_drift"], places=13)
                self.assertEqual(drift["below_0_1_percent"], rel < 0.001)
                if rel < 0.001:
                    passed.append((i, j))
        self.assertEqual(passed, [(0, 2)])
        for pair in d["adjacent_tracking"]:
            if pair["grid"] == "N81":
                self.assertEqual(pair["permutation"], [0, 1, 2, 3])
                self.assertGreater(min(pair["paired_subspace_singular_values"]), 0.998)

    def test_124_low_gain_rank_exchange_survives_four_mode_matching(self):
        d = load("even-low-cluster")
        bridge = {s["gain"]: s for s in load("positive-even-bridge")["states"]}
        self.assertEqual([x["gain"] for x in d["states"]], [0.02, 0.03, 0.04])
        for state in d["states"]:
            prior = bridge[state["gain"]]
            self.assertEqual(state["source"]["sha256"], prior["source"]["sha256"])
            self.assertTrue(state["accepted_controls"])
            self.assertEqual(len(state["modes"]), 4)
            for i, mode in enumerate(state["modes"]):
                self.assertTrue(mode["accepted"])
                self.assertGreater(mode["rate"] if i == 0 else -mode["rate"], 0)
                if i < 2:
                    self.assertAlmostEqual(mode["rate"], prior["modes"][i]["rate"], places=11)
                self.assertLess(max(mode["independent_action_residual_5N"],
                                    mode["full_retained_action_residual_5N"]), 1e-10)
        self.assertEqual([t["permutation"] for t in d["tracking"]], [[0, 2, 1, 3], [0, 1, 2, 3]])
        for t in d["tracking"]:
            self.assertTrue(t["accepted"])
            self.assertGreater(min(t["overlaps"]), 0.975)
            self.assertGreater(min(t["decaying_subspace_qr_cosines"]), 0.986)

    def test_124_odd_rates_decay_but_miss_bandwidth_threshold(self):
        d = load("positive-odd-bandwidth")
        self.assertTrue(d["all_states_accepted"])
        self.assertFalse(d["branch_claim_allowed"])
        self.assertEqual(d["seed"]["sha256"], load("positive-odd-endpoint")["states"][0]["input"]["sha256"])
        self.assertEqual(d["identity_anchor"]["rate_tolerance_kind"], "relative")
        self.assertLess(d["identity_anchor"]["max_relative_rate_error"], 0.01)
        self.assertEqual(d["identity_anchor"]["permutation"], [1, 0])
        self.assertEqual(d["real_rate_sign_change_brackets"], [])
        self.assertEqual(len(d["states"]), 3)
        self.assertEqual(d["sensitivity_test"]["threshold"], 0.001)
        self.assertEqual(d["sensitivity_test"]["within_threshold_flags"], [False] * 6)
        for i, row in enumerate(d["states"]):
            even = load("even-bandwidth")["states_N81"][i]
            old = load("positive-odd-quadrature")["states"][i]
            self.assertEqual(row["target_excess_gain"], even["gain"])
            self.assertEqual(row["target_excess_gain"], old["target_excess_gain"])
            self.assertEqual(row["input"]["sha256"], even["source"]["sha256"])
            c = row["n63_5n_comparison"]
            self.assertEqual(c["evidence_field_sha256"], old["input"]["sha256"])
            self.assertEqual(c["exchange_signs_match"], [True, True])
            if i:
                self.assertGreater(min(row["mode_assignment"]["overlaps"]), 0.9)
            for k, rate in enumerate(row["rates_by_identity"]):
                self.assertLess(rate, 0)
                drift = abs((rate - old["rates_by_identity"][k]) / rate)
                self.assertGreater(drift, 0.001)
                self.assertAlmostEqual(drift, c["relative_rate_difference"][k], places=12)

    def test_124_spatial_field_links_to_459_and_counts_rejected_steps(self):
        field = load("spatial-495")
        source = load("spatial-459")
        self.assertEqual(field["input_sha256"], source["output_sha256"])
        for key in ("q", "mu", "bias", "m"):
            self.assertEqual(field[key], source[key])
        self.assertEqual([field[k] for k in ("n", "m", "p", "fine_diagnostic_p")],
                         [495, 96, 1485, 2475])
        self.assertTrue(field["stationary_solve_performed"])
        self.assertFalse(field["stability_claim_allowed"])
        self.assertEqual(field["schedule"]["nodes"], field["aperture_nodes"])
        self.assertEqual(field["aperture_nodes"], 4698)
        self.assertLessEqual(field["schedule"]["bound"], 1e-8)
        rows = field["rows"]
        self.assertEqual(field["nonlinear_calls"], len(rows))
        self.assertEqual([r["iteration"] for r in rows], list(range(1, 55)))
        self.assertEqual([r["iteration"] for r in rows if not r["accepted"]], [1])
        self.assertEqual([r["iteration"] for r in rows if r["history"] == 0],
                         [1, 2, 11, 12, 32, 41])
        accepted = [r for r in rows if r["accepted"]]
        self.assertTrue(all(x["rms"] > y["rms"] for x, y in zip(accepted, accepted[1:])))
        self.assertEqual(accepted[-1]["max"], field["fresh_map_validation"]["max"])
        for key in ("fresh_map_validation", "fine_residual_diagnostic", "inversion_validation"):
            self.assertTrue(0 <= field[key]["rms"] <= field[key]["max"] <= 1e-12)
        self.assertAlmostEqual(field["relative_l2_to_n459"], 5.76509827726156e-5, delta=1e-14)
        self.assertAlmostEqual(field["warm_interpolation_drift"]["max"],
                               0.0031818005990306, delta=1e-14)

    def test_124_n33_third_decay_bracket_excludes_two_unresolved_modes(self):
        study = load("schur-33")
        scan = load("gap-scan")
        row = study["row"]
        self.assertEqual(study["source"]["sha256"], scan["rows"][-1]["field"]["sha256"])
        self.assertEqual(study["source"]["sha256"], load("schur-fft")["sources"]["N33"]["sha256"])
        for key in ("q", "mu", "bias"):
            self.assertEqual(study[key], scan[key])
        self.assertEqual([row[k] for k in ("n", "m", "response_grid", "aperture_nodes")],
                         [33, 96, 165, 297])
        for grid in ("5", "7"):
            self.assertLessEqual(row["stationary_5n_7n"][grid]["max"], 1e-12)
        for key in ("schur_eigenvalues", "generalized_H_vs_S_eigenvalues"):
            self.assertEqual(len(row[key]), 2178)
            self.assertEqual(sorted(row[key]), row[key])
        budget = row["error_budget"]
        self.assertEqual(budget["combined"], budget["action_error"] + budget["diagonalization_residual"])
        self.assertLess(budget["combined"], 4e-11)
        spectrum = row["schur_eigenvalues"]
        self.assertEqual(row["ordinary_schur_excluded_modes"], 2)
        self.assertLess(max(map(abs, spectrum[:2])), budget["combined"])
        high = row["high_reconstruction"]
        self.assertLess(high["max_relative_residual"], 1e-11)
        lower = min(spectrum[2] - budget["combined"], row["high_coercivity_bound"]["coercivity"])
        lower /= row["slope_range"][1] * (1 + high["coupling_sigma_upper"]) ** 2
        self.assertAlmostEqual(lower, row["conditional_full_minus_J_lower_bound_after_two"], places=14)
        upper = row["three_mode_ritz_upper_bound_full_minus_J"]
        self.assertEqual(row["three_mode_ritz_rank"], 3)
        self.assertEqual(upper, max(row["three_mode_ritz_values"]))
        measured = scan["third_rate_trend"][-1]["third_rate"]
        self.assertTrue(0 < lower <= measured <= upper)

    def test_124_n33_annuli_reproduce_conditional_damping_interval(self):
        import math
        report, schur = load("translation-33"), load("schur-33")
        self.assertEqual((report["n"], report["m"]), (33, 96))
        margin = report["floating_margin"]
        self.assertEqual(margin, 5e-12)
        self.assertEqual(report["field"]["sha256"], schur["source"]["sha256"])
        for key in ("q", "mu", "bias"):
            self.assertEqual(report[key], schur[key])
        provenance = report["schur_provenance"]
        raw = (ROOT / "reports/bressloff-schur-33.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertIn(provenance["sha256"], {
            hashlib.sha256(raw.replace(b"\n", sep)).hexdigest() for sep in (b"\n", b"\r\n")})
        bound = provenance["ordinary_only_complement_bound"]
        self.assertIs(bound["uses_generalized_spectrum"], False)
        control = report["control"]
        self.assertTrue(control["post_analysis_weyl"]["weyl_ordering_satisfied"])
        self.assertLess(max(map(abs, control["ordinary_eigenvalues_first_four"][:2])), margin)
        self.assertEqual(control["primary_solve_info"], [0] * 4)
        self.assertEqual(control["weighted_E2_solve_info"], [0] * 8)
        for key in ("complement_solve_max_relative_residual", "weighted_E2_solve_max_relative_residual"):
            self.assertLess(control[key], 1e-10)
        rows = control["annulus_rows"] + control["geometric_grid_rows"]
        self.assertEqual(len(rows), 26)
        union = []
        for x in sorted(rows, key=lambda row: row["a"]):
            a, b, g, w, tau = (x[k] for k in ("a", "b", "g", "w", "tau"))
            self.assertTrue(0 < a < b)
            self.assertAlmostEqual(g, bound["lower_bound"] - control["basis_defect"], places=14)
            l1, l2, l3, l4 = (x["l" + str(i)] for i in range(1, 5))
            v = math.hypot(1, b*w)
            delta = tau + b*l1 + b**2*l2/2 + b**3*l3/6
            self.assertGreater(g, delta)
            self.assertTrue(x["weyl_ordering"])
            loss = tau*(v/a)**2 + b*x["t3"] + b**2*(l2*w*w/2 + l3*w/3 + l4*v*v/24 + b*l3*w*w/6)
            remainder = (x["e0"] + tau*v)/a + x["e1"] + b**2*(x["e3"] + b*(l3*w/6 + l4*v/24))
            penalty = (b*x["weighted_e2"]*math.sqrt(g) + remainder)**2/(g - delta)
            lower = x["k"] + (min(0, x["projected"]) - margin)/a**2 - x["linear_norm"]/a - loss - penalty
            self.assertAlmostEqual(lower, x["normalized_lower_coefficient"], places=14)
            self.assertTrue(x["positive"] and lower > 0)
            if union and a <= union[-1][1]:
                union[-1][1] = max(union[-1][1], b)
            else:
                union.append([a, b])
        self.assertEqual(union, [[3.7e-5, 0.009859479091980988]])
        for data in (report, load("translation-27")):
            self.assertEqual(data["control"]["conditional_positive_radii"]["connected_union"], union)
        checks = control["direct_endpoint_checks"]
        self.assertEqual({(x["radius"], x["angle"]) for x in checks},
                         {(r, a) for r in (1e-4, 5e-4, union[-1][1]) for a in (0., 0.4579891389831067)})
        for x in checks:
            self.assertLess(x["max_eigsh_residual"], 1e-13)
            self.assertGreater(min(x["eigenvalues_first_four"]), margin)

    def test_124_two_modes_at_495_share_the_verified_field(self):
        field = load("spatial-495")
        modes = load("spatial-modes-495")
        prior = load("spatial-modes-459")
        self.assertEqual(modes["status"], "assembled")
        self.assertEqual((modes["n"], modes["m"], modes["aperture_nodes"]), (495, 96, 4698))
        self.assertEqual(modes["shift"], prior["shift"])
        for name in ("first", "neighbor"):
            row = modes[name]
            e = row["eigenpair"]
            warm = prior[name]["eigenpair"]
            self.assertEqual(row["input"]["sha256"], field["output_sha256"])
            self.assertEqual(row["warm_start"]["sha256"], warm["vector_sha256"])
            self.assertEqual(row["status"], "converged")
            self.assertTrue(row["output_written"])
            self.assertAlmostEqual(e["vector_norm"], 1., places=10)
            self.assertGreater(e["warm_overlap"], 0.99994)
            self.assertLess(e["shifted_rate"], 0.)
            self.assertLess(e["eigen_residual"], 4e-12)
            for key in ("metric_residual", "physical_residual"):
                self.assertTrue(0 <= e["independent_check"][key] < 1e-11)
            diff = modes["relative_rate_differences"][name + "_459_to_495"]
            self.assertAlmostEqual(diff["relative"], abs(1 - warm["shifted_rate"] / e["shifted_rate"]))
            self.assertLess(diff["relative_interval"][1], .001)
        neighbor = modes["neighbor"]
        self.assertEqual(neighbor["saved_mode"]["sha256"], modes["first"]["eigenpair"]["vector_sha256"])
        for key in ("projected_residual", "original_full_unprojected_residual"):
            self.assertLess(neighbor["eigenpair"][key], 4e-12)
        self.assertLess(neighbor["eigenpair"]["d_weighted_orthogonality"], 1e-10)

    def test_125_forecasts_scored_against_both_495_modes(self):
        from bressloff_spatial_score_495 import score_documents
        report = load("spatial-score-495")
        self.assertEqual(report, score_documents(load("spatial-forecast-495"), load("spatial-modes-495")))
        self.assertEqual(report["provenance"]["forecast_freeze_sha256"],
                         "06e7769c503293d7ed549873f36a703adaaa512aff05245aebf0ac44126e02f4")
        self.assertEqual(report["primary_model"], "inverse")
        self.assertEqual(report["summary"]["prediction_count"], 14)
        self.assertEqual(report["summary"]["within_combined_uncertainty_count"], 0)
        for group in report["modes"].values():
            misses = {key for key, row in group["models"].items()
                      if abs(row["signed_error"]) > 0.001 * abs(group["actual_signed_rate"])}
            self.assertEqual(misses, {"constant"})

    def test_124_integration_and_vectors_for_both_refinements(self):
        from bressloff_refinement_budget import compare
        from bressloff_spatial_step_495 import check_transfer_radius
        prior = load("spatial-step-459")
        pair = load("spatial-modes-495")
        step = load("spatial-step-495")
        self.assertEqual(step["shift"], pair["shift"])
        for key in ("first", "neighbor"):
            old = step["rows"]["459-" + key]
            new = step["rows"]["495-" + key]
            self.assertEqual(old, prior["rows"]["459-" + key])
            self.assertEqual(new["field_sha256"], pair[key]["input"]["sha256"])
            eigen = pair[key]["eigenpair"]
            self.assertEqual(new["vector_sha256"], eigen["vector_sha256"])
            self.assertEqual(new["residual"], eigen["independent_check"]["metric_residual"])
            self.assertEqual(new["rate"], eigen["shifted_rate"])
            check_transfer_radius(new["transfer"])
            self.assertEqual(new["radius"], new["transfer"]["transferred_radius"])
            comparison = step["comparisons"][key]
            self.assertEqual(comparison, compare(old, new))
            self.assertLess(comparison["integrated"]["relative_interval"][1], .001)
            self.assertEqual(step["motion"]["retained_459"][key], prior["changes"]["459-" + key]["motion"])
            motion = step["motion"]["new_495"][key]
            self.assertAlmostEqual(motion["absolute_cosine"], eigen["warm_overlap"], places=11)
            self.assertAlmostEqual(motion["squared_change"],
                                   motion["shell_norm"] ** 2 + motion["retained_change_norm"] ** 2)
            self.assertAlmostEqual(motion["shell_fraction_of_squared_change"],
                                   motion["shell_norm"] ** 2 / motion["squared_change"])

    def test_123_completed_reports_are_guarded_diagnostics(self):
        stems = (
            "shape-exchange", "transverse-arm", "exchange-refinement",
            "exchange-mask", "translation-parity", "translation-cubic",
            "translation-weighted", "translation-inner",
        )
        reports = [load(stem) for stem in stems]
        self.assertTrue(all(r["model_family"] == "bressloff_orientation_hypercolumn"
                            for r in reports))
        self.assertTrue(all(r["source_key"] == "bressloff-2001" for r in reports))
        self.assertTrue(all(not r["calibration_claim_allowed"] and
                            not r["stability_claim_allowed"] for r in reports))
        self.assertTrue(all(r["rights_status"] == "generated summary metrics only"
                            for r in reports))

    def test_123_shape_exchange_has_signed_parity_brackets(self):
        report = load("shape-exchange")
        self.assertEqual(report["format"], "bressloff-shape-exchange-v3")
        self.assertEqual(len(report["rows"]), 10)
        brackets = report["sign_brackets"]
        self.assertEqual([(b["parity"], b["lower_ratio"], b["upper_ratio"])
                          for b in brackets], [
                              ("even", 0.6794, 0.679739),
                              ("even", 0.9975, 1.0025),
                              ("odd", 0.9975, 1.0025),
                          ])
        self.assertLess(brackets[0]["lower_rate"], 0.0)
        self.assertGreater(brackets[0]["upper_rate"], 0.0)
        self.assertGreater(brackets[0]["adjacent_cosine"], 0.999)
        for bracket in brackets:
            self.assertLess(bracket["lower_selected_parity_residual"], 1e-6)
            self.assertLess(bracket["upper_selected_parity_residual"], 1e-6)
        self.assertTrue(all(row["stationary"]["reflection_field_relative"] < 1e-8
                            for row in report["rows"]))

    def test_123_transverse_arm_matches_all_states_on_x_greater_y(self):
        states = load("transverse-arm")["states"]
        self.assertEqual(len(states), 12)
        self.assertEqual(sum(state["x"] > state["y"] for state in states), 12)
        self.assertEqual(sum(state["modes"][0]["rate"] > 0.0 for state in states), 12)
        self.assertEqual(sum(state["modes"][1]["rate"] < 0.0 for state in states), 12)
        self.assertTrue(all(state["field_inversion_parity_residual"] == 0.0
                            for state in states))
        self.assertTrue(all(state["field_residuals_5N"]["independent"] < 1e-12
                            for state in states))
        self.assertEqual([state["alpha"] for state in states[-4:]], [4.0, 6.0, 8.0, 10.0])

    def test_123_exchange_refinement_tracks_gain_alpha_defects_and_overlaps(self):
        report = load("exchange-refinement")
        states = report["states"]
        self.assertEqual(report["cutoffs"], [31, 37, 45])
        self.assertEqual(len(states), 6)
        for alpha in (8.0, 10.0):
            group = [s for s in states if s["alpha"] == alpha]
            self.assertEqual([s["n"] for s in group], [31, 37, 45])
            self.assertTrue(all(s["gain"] == group[0]["gain"] for s in group))
            self.assertLess(group[-1]["selected_mode_exchange_defects"][
                "growing_original_vector_plus_residual"],
                group[0]["selected_mode_exchange_defects"][
                    "growing_original_vector_plus_residual"])
            self.assertTrue(all(value > 0.999 for value in
                                group[-1]["adjacent_overlap_with_N31_fourier_padding"]))
            self.assertTrue(all(value > 0.999 for value in
                                group[-1]["adjacent_overlap_N37_to_N45_fourier_padding"]))
        self.assertGreater(report["parent_defects"]["decaying_N31"],
                           report["parent_defects"]["growing_N31"])

    def test_123_exchange_mask_separates_closed_and_full_residuals(self):
        report = load("exchange-mask")
        square, masked = report["rows"]
        self.assertEqual((square["domain"], masked["domain"]),
                         ("square", "reflection_invariant"))
        self.assertFalse(square["mask_closed_under_exchange"])
        self.assertTrue(masked["mask_closed_under_exchange"])
        self.assertEqual(square["mask_count"], 31 * 31)
        self.assertEqual(masked["mask_count"], 721)
        control = load("exchange-refinement")["states"][3]
        self.assertEqual(control["gain"], square["gain"])
        for j, key in enumerate(("odd_residual", "even_residual")):
            mode = masked["modes"][j]
            self.assertAlmostEqual(square["modes"][j]["rate"], control["modes"][j]["rate"], delta=1e-11)
            self.assertLess(mode["physical_unprojected_parity"][key], 1e-9)
            self.assertGreater(square["modes"][j]["physical_unprojected_parity"][key], 1e-6)
            self.assertLess(mode["masked_5N_eigen_residual"], 1e-10)
            self.assertGreater(mode["unmasked_5N_eigen_residual"], 1e-7)
        for row in (square, masked):
            for order in ("3", "5"):
                self.assertLess(row["residuals"][order]["masked_stationary"], 1e-12)
                self.assertLess(row["residuals"][order]["masked_independent"], 1e-12)
        self.assertLess(square["full_unmasked_residual_3N"], 1e-12)
        self.assertGreater(masked["full_unmasked_residual_3N"], 1e-8)
        self.assertLess(abs(report["comparison"]["first_rate_shift_invariant_minus_square"]), 1e-9)

    def test_123_translation_parity_has_positive_old_and_new_controls(self):
        report = load("translation-parity")
        parity = report["parity"]
        self.assertEqual(len(parity["old_formula_annuli"]), 4)
        self.assertEqual(len(parity["parity_formula_annuli"]), 24)
        self.assertTrue(all(row["normalized_lower_coefficient"] > 0.0
                            for row in parity["old_formula_annuli"]))
        self.assertTrue(all(row["normalized_lower_coefficient"] > 0.0
                            for row in parity["parity_formula_annuli"]))
        self.assertTrue(report["control"]["weyl_ordering_satisfied"])
        self.assertLess(report["control"]["baseline_invariance_residual"], 1e-12)
        self.assertLess(parity["field_odd_relative"], 1e-12)
        self.assertLess(max(parity["H_derivative_parity_action_residuals"]), 1e-8)

    def test_123_translation_cubic_tiles_positive_annulus_and_records_metadata(self):
        report = load("translation-cubic")
        control = report["control"]
        rows = control["geometric_grid_rows"]
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(row["positive"] for row in rows[:18]))
        self.assertTrue(all(not row["positive"] for row in rows[-2:]))
        for left, right in zip(rows, rows[1:]):
            self.assertAlmostEqual(left["b"], right["a"], delta=1e-12)
        radii = control["conditional_positive_radii"]
        self.assertEqual(radii["status"], "positive conditional annulus")
        self.assertAlmostEqual(radii["qualifying_union"][0], 7e-5, delta=1e-8)
        self.assertLess(radii["qualifying_union"][1], control["angular_metadata"]["weak_radius"])
        self.assertTrue(control["evidence"]["weyl_ordering"])
        self.assertEqual(control["angular_metadata"]["circle_enclosure"]["grid_count"], 65536)

    def test_123_translation_weighted_closes_cubic_gap(self):
        cubic = load("translation-cubic")["control"]["conditional_positive_radii"]
        weighted = load("translation-weighted")
        control = weighted["control"]
        self.assertTrue(control["weyl_ordering_satisfied"])
        self.assertTrue(all(row["positive"] for row in control["geometric_grid_rows"]))
        self.assertAlmostEqual(control["conditional_positive_radii"]["connected_union"][0][1],
                               weighted["weak_radius"], delta=1e-12)
        self.assertGreater(control["conditional_positive_radii"]["connected_union"][0][1],
                           cubic["qualifying_union"][1])
        self.assertGreater(control["weighted_E2_solve_max_relative_residual"], 0.0)
        self.assertLess(control["weighted_E2_solve_max_relative_residual"], 1e-9)
        self.assertEqual(control["evidence"]["dimension"], [21, 21, 96])

    def test_123_inner_intervals_share_endpoint_and_preserve_failed_brackets(self):
        report = load("translation-inner")
        n15 = report["grid_results"]["n15_parity"]
        n21 = report["grid_results"]["n21_weighted"]
        self.assertAlmostEqual(report["common_endpoint"], 3.7e-5, delta=1e-12)
        self.assertEqual(n15["rounded_inner_endpoint"], 3.6e-5)
        self.assertEqual(n21["rounded_inner_endpoint"], 3.7e-5)
        self.assertFalse(n15["bracket"]["failed"]["positive"])
        self.assertTrue(n15["bracket"]["successful"]["positive"])
        self.assertFalse(n21["bracket"]["failed"]["positive"])
        self.assertTrue(n21["bracket"]["successful"]["positive"])
        self.assertTrue(n21["bracket"]["failed"]["old_coefficient"] < 0.0)
        self.assertTrue(n21["bracket"]["successful"]["new_coefficient"] > 0.0)
        self.assertEqual(report["constants"]["n15_parity"]["allowance"], 5e-12)
        self.assertEqual(report["constants"]["n21_weighted"]["allowance"], 5e-12)

    def test_123_inner_allowance_metadata_and_replay_guards(self):
        report = load("translation-inner")
        n15 = report["grid_results"]["n15_parity"]
        n21 = report["grid_results"]["n21_weighted"]
        self.assertEqual(n15["replayed_rows"], 24)
        self.assertEqual(n21["replayed_rows"], 24)
        self.assertEqual(n21["allowances"]["1e-11"]["rounded_inner_endpoint"], 5.1e-5)
        self.assertIsNone(n21["allowances"]["2e-11"]["rounded_inner_endpoint"])
        self.assertEqual(report["validation"]["linked_rows_per_grid"], 24)
        self.assertTrue(report["validation"]["strict_claim_flags"])
        self.assertEqual(report["validation"]["weyl_ordering"], {"n15": True, "n21": True})
        self.assertEqual(report["validation"]["excluded_weighted_broad_row"],
                         [0.0005, report["validation"]["weak_radius"]])
        for allowance, endpoint in (("1e-11", 5e-5), ("2e-11", 7e-5)):
            self.assertEqual(n15["allowances"][allowance]["rounded_inner_endpoint"], endpoint)
            self.assertFalse(n15["allowances"][allowance]["bracket"]["failed"]["positive"])
            self.assertTrue(n15["allowances"][allowance]["bracket"]["successful"]["positive"])

    def test_123_odd_mode_identities_swap_rank_but_both_decay(self):
        study = load("positive-odd-extension")
        rows = study["states"]
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["input"]["sha256"],
                         load("exchange-refinement")["states"][-1]["field"]["sha256"])
        self.assertEqual([r["target_excess_gain"] for r in rows[1:]], [.02, .03, .04, .05, .06])
        self.assertEqual(study["real_rate_sign_change_brackets"], [])
        for i, row in enumerate(rows):
            self.assertEqual([m["rank_at_state"] for m in row["identity_modes"]],
                             [1, 2] if i < 2 else [2, 1])
            if i:
                self.assertGreater(min(row["mode_assignment"]["overlaps"]), .9)
            for mode, sign in zip(row["identity_modes"], [1, -1]):
                self.assertGreater(sign * mode["exchange_correlation"], .99)
                self.assertLess(mode["rate"], 0)
                self.assertGreater(mode["retained_norm_fraction"], .99)
                self.assertLess(mode["full_5n_projected_quotient_eigen_residual"], 1e-10)

    def test_123_positive_arm_high_gain_stops_at_fine_residual_failure(self):
        import hashlib
        prior = load("positive-odd-extension")["states"][-1]
        high = load("positive-odd-high")
        self.assertEqual(high["source"]["sha256"], prior["input"]["sha256"])
        for filename, digest in high["control_sha256"].items():
            data = (ROOT / filename).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
        states = high["states"]
        self.assertEqual([s["target_excess_gain"] for s in states], [.06, .07, .08])
        self.assertEqual(high["anchor_permutation"], prior["mode_assignment"]["permutation"])
        for left, right in zip(states[0]["rates_by_identity"], prior["rates_by_identity"]):
            self.assertAlmostEqual(left, right, delta=1e-12)
        for i, row in enumerate(states):
            if i:
                self.assertGreater(min(row["mode_assignment"]["overlaps"]), .9)
            for mode in row["identity_modes"]:
                self.assertLess(mode["full_5n_projected_quotient_eigen_residual"], 1e-10)
                self.assertLess(mode["rate"], 0)
            for sample in ("3", "5"):
                self.assertLess(max(row["controls"][sample].values()), 1e-12)
        self.assertFalse(high["real_rate_sign_change_brackets"])
        failed = high["failure"]
        self.assertEqual(failed["gain"], .09)
        self.assertFalse(failed["accepted_state"])
        self.assertLess(max(failed["controls"]["3"].values()), 1e-12)
        self.assertGreater(min(failed["controls"]["5"].values()), 1e-12)

    def test_123_positive_arm_refinement_moves_the_sampling_limit(self):
        coarse = load("positive-odd-high")
        fine = load("positive-odd-refined")
        self.assertEqual(fine["seed"]["sha256"], coarse["source"]["sha256"])
        self.assertEqual(fine["failed_targets"], [.10])
        states = fine["states"]
        self.assertEqual([r["target_excess_gain"] for r in states], [.06, .07, .08, .09, .10])
        self.assertEqual(states[0]["mode_assignment"]["prior_target_excess_gain"], .06)
        for row in states[:-1]:
            self.assertEqual(row["input"]["shape"], [63, 63, 48])
            self.assertEqual(row["mode_assignment"]["permutation"], [1, 0])
            self.assertEqual(len(row["identity_modes"]), 2)
            for mode in row["identity_modes"]:
                self.assertLess(mode["rate"], 0)
                self.assertLess(mode["full_5n_projected_quotient_eigen_residual"], 1e-10)
            for key in ("3", "5"):
                self.assertLess(max(row["controls"][key].values()), 1e-12)
        for a, b in zip(coarse["states"][-1]["rates_by_identity"], states[2]["rates_by_identity"]):
            self.assertTrue(.011 < abs(a / b - 1) < .014)
        failed = states[-1]
        self.assertEqual(failed["returned_modes"], [])
        self.assertFalse(failed["failure"]["tolerance_relaxation"])
        self.assertGreater(failed["controls"]["5"]["stationary_residual"], 7e-12)

    def test_123_positive_arm_n81_limits(self):
        study = load("positive-odd-endpoint")
        previous = load("positive-odd-refined")["states"][-2]
        self.assertEqual(study["seed"], previous["input"])
        self.assertEqual(study["failed_targets"], [.095])
        first, failed = study["states"]
        self.assertEqual(first["target_excess_gain"], previous["target_excess_gain"])
        self.assertEqual(first["input"]["shape"], [81, 81, 48])
        self.assertTrue(first["anchor_rate_guard"]["accepted"])
        for a, b in zip(previous["rates_by_identity"], first["rates_by_identity"]):
            self.assertTrue(.012 < abs(a / b - 1) < .015)
            self.assertLess(b, 0)
        self.assertEqual(failed["target_excess_gain"], .095)
        self.assertEqual(failed["rates_by_identity"], [])
        self.assertLess(failed["controls"]["3"]["stationary_residual"], 1e-12)
        self.assertGreater(failed["controls"]["5"]["stationary_residual"], 1e-12)

    def test_123_n27_schur_brackets_independent_generalized_rate(self):
        schur = load("schur-27")
        scan = load("gap-scan")
        row = schur["row"]
        self.assertEqual(schur["source"]["sha256"], scan["fields"]["27"]["sha256"])
        for key in ("q", "mu", "bias"):
            self.assertEqual(schur[key], scan[key])
        for k in ("5", "7"):
            self.assertLess(row["stationary_5n_7n"][k]["max"], 1e-12)
        for key in ("schur_eigenvalues", "generalized_H_vs_S_eigenvalues"):
            spectrum = row[key]
            self.assertEqual(len(spectrum), 2 * 27 ** 2)
            self.assertEqual(sorted(spectrum), spectrum)
        self.assertEqual(row["ordinary_schur_excluded_modes"], 2)
        budget = row["error_budget"]
        self.assertEqual(budget["combined"], budget["action_error"] + budget["diagonalization_residual"])
        self.assertLess(budget["combined"], 4e-11)
        lower = min(row["schur_eigenvalues"][2] - budget["combined"],
                    row["high_coercivity_bound"]["coercivity"])
        lower /= (1 + row["high_reconstruction"]["coupling_sigma_upper"]) ** 2 * row["slope_range"][1]
        self.assertAlmostEqual(lower, row["conditional_full_minus_J_lower_bound_after_two"], delta=1e-15)
        direct = next(r["scan"] for r in scan["rows"] if r["n"] == 27)["eigenpairs"][2]
        self.assertGreater(lower, .00175)
        self.assertLess(lower, direct["rate"][0])
        self.assertLess(direct["rate"][0], row["three_mode_ritz_upper_bound_full_minus_J"])

    def test_123_quadrature_recovers_positive_arm_endpoint(self):
        study = load("positive-odd-quadrature")
        prior = load("positive-odd-refined")["states"]
        self.assertEqual(study["seed"]["sha256"], prior[-2]["input"]["sha256"])
        self.assertEqual(study["identity_anchor"]["source_rates_by_identity"], prior[-2]["rates_by_identity"])
        self.assertLess(study["identity_anchor"]["max_rate_error"], 1e-8)
        self.assertFalse(study["real_rate_sign_change_brackets"])
        self.assertEqual(study["gains"], [.09, .095, .1])
        for i, row in enumerate(study["states"]):
            self.assertEqual(row["target_excess_gain"], study["gains"][i])
            self.assertEqual(row["input"]["shape"], [63, 63, 48])
            pinning = row["translation_pinning"]["direct_normalized_translation_derivative_l2"]
            for key in ("5", "7"):
                self.assertLess(max(row["controls"][key].values()), 1e-12)
                self.assertLess(max(pinning[key]), 2e-10)
            if i:
                self.assertGreater(min(row["mode_assignment"]["overlaps"]), .999)
                self.assertGreater(row["controls"]["3"]["stationary_residual"], 1e-12)
            for k, rank in enumerate(row["mode_assignment"]["permutation"]):
                mode = row["modes"][rank]
                self.assertEqual(mode["rate"], row["rates_by_identity"][k])
                self.assertLess(mode["full_7n_projected_quotient_eigen_residual"], 1e-10)
                self.assertLess(mode["rate"], 0)
        self.assertGreater(prior[-1]["controls"]["5"]["stationary_residual"], 7e-12)
        self.assertLess(study["states"][-1]["controls"]["7"]["stationary_residual"], 6e-15)

    def test_123_inversion_even_growth_persists_while_odd_modes_decay(self):
        even = load("positive-even-high")
        odd = load("positive-odd-quadrature")
        self.assertEqual(len(even["states"]), 3)
        for r, s in zip(even["states"], odd["states"]):
            self.assertEqual(r["source"]["sha256"], s["input"]["sha256"])
            self.assertEqual(r["gain"], s["target_excess_gain"])
            self.assertTrue(r["accepted_controls"])
            self.assertLess(max(s["rates_by_identity"]), 0)
            self.assertGreater(r["modes"][0]["rate"], 0)
            self.assertLess(r["modes"][1]["rate"], 0)
            for mode in r["modes"]:
                self.assertLess(mode["full_jacobian_residual_7n"], 1e-10)
                self.assertLess(mode["independent_jacobian_residual_7n"], 1e-10)
        self.assertTrue(even["key_finding"]["growth_persists_on_samples"])
        self.assertFalse(even["key_finding"]["growth_rate_increases_end_to_end"])
        self.assertEqual(even["tracking"][0]["ambiguous"], [False, True])

    def test_123_weighted_n27_replays_the_same_annulus(self):
        import hashlib
        import bressloff_translation_weighted as weighted
        doc = load("translation-27")
        source = (ROOT / "reports" / "bressloff-schur-27.json").read_bytes()
        # The recorded digest covers the producer's line endings. Git can
        # check out the same report with LF or CRLF, as in the N33 replay.
        lf = source.replace(b"\r\n", b"\n")
        self.assertIn(doc["schur_provenance"]["sha256"], {
            hashlib.sha256(lf.replace(b"\n", sep)).hexdigest() for sep in (b"\n", b"\r\n")})
        schur = json.loads(source)
        self.assertEqual(schur["source"]["sha256"], doc["field"]["sha256"])
        c = doc["control"]
        self.assertTrue(c["post_analysis_weyl"]["weyl_ordering_satisfied"])
        self.assertEqual(c["conditional_positive_radii"]["connected_union"],
                         [[.000037, .009859479091980988]])
        self.assertEqual(len(c["direct_endpoint_checks"]), 6)
        for check in c["direct_endpoint_checks"]:
            self.assertGreater(min(check["eigenvalues_first_four"]), 0)
            self.assertLess(check["max_eigsh_residual"], 1e-12)
        rows = c["annulus_rows"] + c["geometric_grid_rows"]
        self.assertEqual(len(rows), 26)
        for r in rows:
            keys = ("projected", "linear_norm", "k", "e0", "e1", "w", "tau", "l1",
                    "l2", "l3", "l4", "t3", "e2", "e3", "weighted_e2", "g", "weyl_ordering")
            replay = weighted.row_coefficients(r["a"], r["b"], **{key: r[key] for key in keys})
            self.assertTrue(replay["positive"])
            self.assertAlmostEqual(r["normalized_lower_coefficient"],
                                   replay["normalized_lower_coefficient"], delta=1e-15)

    def test_123_angular_field_matches_input_and_accepted_history(self):
        field = load("angular-459")
        self.assertEqual(field["input_sha256"], load("spatial-459")["output_sha256"])
        self.assertEqual(field["output"]["shape"], [459, 459, 120])
        self.assertTrue(field["stationary_solve_performed"])
        self.assertEqual(field["accepted_steps"], len(field["rows"]))
        self.assertEqual([r["step"] for r in field["rows"]], list(range(1, 18)))
        self.assertTrue(all(x["rms"] > y["rms"] for x, y in zip(field["rows"], field["rows"][1:])))
        self.assertLess(max(field["interpolation_check"].values()), 1e-12)
        for key in ("fresh_map_validation", "fine_residual_diagnostic", "inversion_validation"):
            self.assertLessEqual(field[key]["max"], 1e-12)

    def test_123_even_cluster_follows_shape_instead_of_rate_rank(self):
        d = load("even-cluster")
        states = d["states"]
        self.assertEqual([s["gain"] for s in states], [0.09, 0.095, 0.10])
        same = load("positive-even-high")["states"]
        for s, high in zip(states, same):
            modes = s["modes"]
            self.assertEqual(len(modes), 4)
            self.assertGreater(modes[0]["rate"], 0)
            self.assertTrue(all(m["rate"] < 0 for m in modes[1:]))
            for m in modes:
                self.assertLess(m["full_retained_jacobian_residual_5N"], 1e-10)
                self.assertLess(m["analytic_7N_projected_retained_residual"], 1e-10)
            self.assertEqual(s["source"]["sha256"], high["source"]["sha256"])
        tracking = d["tracking"]
        self.assertEqual([t["permutation"] for t in tracking], [[0, 2, 1, 3], [0, 1, 2, 3]])
        self.assertLess(tracking[0]["overlap_matrix"][1][1], 0.09)
        for t in tracking:
            self.assertGreater(min(t["overlaps"]), 0.995)
            self.assertFalse(any(t["ambiguous"]))
            for p, q in t["paired_exchange_correlations"]:
                self.assertGreater(p * q, 0)
            cosines = t["paired_subspace_singular_values"]
            self.assertEqual(len(cosines), 2)
            self.assertGreater(min(cosines), 0.999)
            self.assertLessEqual(max(cosines), 1.0 + 1e-12)

    def test_123_angular_mode_pair_has_checked_field_and_deflation(self):
        field = load("angular-459")
        pair = load("angular-modes-459")
        warm = load("spatial-modes-459")
        budget = load("angular-budget-459")
        self.assertEqual(pair["status"], "assembled")
        self.assertEqual(pair["input_sha256"], field["output_sha256"])
        self.assertEqual((pair["n"], pair["m"], pair["p"]), (459, 120, 1377))
        self.assertEqual(pair["aperture_nodes"], 4349)
        self.assertEqual(pair["shift"], budget["shift"])
        for k in ("first", "neighbor"):
            side = pair[k]
            mode = side["eigenpair"]
            row = budget["rows"]["459-120-" + k]
            self.assertEqual(side["warm_start"]["sha256"], warm[k]["eigenpair"]["vector_sha256"])
            self.assertEqual(side["input"]["sha256"], row["field_sha256"])
            self.assertEqual(row["field_sha256"], field["output_sha256"])
            self.assertEqual(row["vector_sha256"], mode["vector_sha256"])
            self.assertEqual(row["rate"], mode["shifted_rate"])
            self.assertLess(row["rate"] + row["radius"], 0)
            for key in ("metric_residual", "physical_residual"):
                self.assertLess(mode["independent_check"][key], 1e-11)
        second = pair["neighbor"]
        self.assertEqual(second["saved_mode"]["sha256"], pair["first"]["eigenpair"]["vector_sha256"])
        for key in ("projected_residual", "original_full_unprojected_residual"):
            self.assertLess(second["eigenpair"][key], 1e-11)
        self.assertLess(second["eigenpair"]["d_weighted_orthogonality"], 1e-10)

    def test_123_resolution_rectangle_separates_angular_and_spatial_drift(self):
        d = load("angular-budget-459")
        self.assertEqual(d["benchmark"], 0.001)
        self.assertIsNone(d["forecast"])
        self.assertEqual(len(d["rows"]), 8)
        for k in ("first", "neighbor"):
            a, b, c, e = (d["rows"][prefix + "-" + k]
                          for prefix in ("279-96", "459-96", "279-120", "459-120"))
            for axis, x, y in (("angular_279", a, c), ("angular_459", b, e),
                               ("spatial_96", a, b), ("spatial_120", c, e)):
                comp = d["comparisons"][axis][k]["integrated"]
                diff = abs(x["rate"] - y["rate"])
                error = x["radius"] + y["radius"]
                lo, hi = comp["relative_interval"]
                self.assertAlmostEqual(comp["relative"], diff / abs(y["rate"]), places=14)
                self.assertAlmostEqual(lo, max(0, diff - error) / (abs(y["rate"]) + y["radius"]), places=14)
                self.assertAlmostEqual(hi, (diff + error) / (abs(y["rate"]) - y["radius"]), places=14)
                if axis.startswith("angular"):
                    self.assertEqual(lo, 0)
                    self.assertLess(hi, d["benchmark"])
                else:
                    self.assertGreater(lo, d["benchmark"])
            interaction = d["interactions"][k]
            signed = (e["rate"] - b["rate"]) - (c["rate"] - a["rate"])
            error = sum(row["radius"] for row in (a, b, c, e))
            self.assertEqual(interaction["signed"], signed)
            self.assertEqual(interaction["interval"], [signed - error, signed + error])
            self.assertLess(abs(signed), error)
            self.assertTrue(interaction["includes_zero"])

    def test_125_study_contract(self):
        import bressloff_release as release
        self.assertEqual(release.NAME, "Bressloff-reproduction-1.25")
        self.assertEqual(release.NEW_125_STUDIES, (
            "constrained-path","constrained-response","constrained-gains",
            "constrained-refinement","constrained-harmonics","constrained-wave",
            "spatial-forecast-495","spatial-score-495","constrained-wave-99","wave-origin",
            "translation-origin","translation-polish","roll-bend",
            "roll-curvature","translation-outer","roll-prediction",
            "roll-anchor","translation-edge","translation-increment",
            "translation-cutoff","midpoint-extension","aligned-midpoint",
            "midpoint-match","midpoint-refinement","translation-moment",
            "translation-rank","translation-relative","midpoint-segment",
            "translation-alignment","midpoint-geometry","translation-transfer",
            "midpoint-tube","spatial-field-shell","translation-inner-transfer",
            "midpoint-parity","midpoint-damping","midpoint-even-path",
            "midpoint-validation",
        ))

    def test_125_exact_archive_completeness_links_and_metadata(self):
        import bressloff_release as release
        archive = sources()
        self.assertTrue(set(release.required_125_files()).issubset(archive))
        overview = archive["docs/BRESSLOFF_FIGURE38_125.md"].decode()
        self.assertIn("BRESSLOFF_FIGURE38_124.md", overview)
        for href in re.findall(r"\]\(([^)#]+)", overview):
            if href.startswith(("https://", "http://", "#")):
                continue
            archive_name = posixpath.normpath("docs/" + href)
            self.assertIn(archive_name, archive)
        for helper in (
            "docs/BRESSLOFF_FIGURE38_125.md",
            "tools/test_bressloff_figure38_125.py",
            "tools/bressloff_midpoint_bernstein.py",
            "tools/test_bressloff_midpoint_bernstein.py",
            "docs/BRESSLOFF_MIDPOINT_BERNSTEIN.md",
            "tools/bressloff_midpoint_interval.py",
            "tools/test_bressloff_midpoint_interval.py",
            "docs/BRESSLOFF_MIDPOINT_INTERVAL.md",
            "tools/bressloff_midpoint_coercivity.py",
            "tools/test_bressloff_midpoint_coercivity.py",
            "docs/BRESSLOFF_MIDPOINT_COERCIVITY.md",
            "tools/bressloff_midpoint_radius.py",
            "tools/test_bressloff_midpoint_radius.py",
            "docs/BRESSLOFF_MIDPOINT_RADIUS.md",
        ):
            self.assertIn(helper, release.required_125_files())
            self.assertIn(helper, archive)
        for name in release.NEW_125_STUDIES:
            self.assertIn("BRESSLOFF_" + name.replace("-", "_").upper() + ".md", overview)
            report = load(name)
            self.assertEqual(report["model_family"], "bressloff_orientation_hypercolumn")
            self.assertFalse(report["calibration_claim_allowed"])
            self.assertFalse(report["stability_claim_allowed"])

    def test_124_study_contract(self):
        import bressloff_release as release
        self.assertEqual(release.NEW_124_STUDIES, (
            "positive-even-bridge","even-low-cluster","positive-odd-bandwidth",
            "even-bandwidth","schur-fft","schur-33",
            "translation-33","spatial-495","spatial-modes-495","spatial-step-495",
        ))

    def test_124_exact_archive_completeness_links_and_metadata(self):
        import bressloff_release as release
        archive = sources()
        self.assertTrue(set(release.required_124_files()).issubset(archive))
        overview = archive["docs/BRESSLOFF_FIGURE38_124.md"].decode()
        self.assertIn("BRESSLOFF_FIGURE38_123.md", overview)
        for href in re.findall(r"\]\(([^)#]+)", overview):
            if href.startswith(("https://", "http://", "#")):
                continue
            archive_name = posixpath.normpath("docs/" + href)
            self.assertIn(archive_name, archive)
        for helper in (
            "docs/BRESSLOFF_FIGURE38_124.md",
            "tools/bressloff_spatial_newton.py",
            "tools/test_bressloff_spatial_newton.py",
            "docs/BRESSLOFF_SPATIAL_NEWTON.md",
            "tools/bressloff_spatial_stream.py",
            "tools/test_bressloff_spatial_stream.py",
            "docs/BRESSLOFF_SPATIAL_STREAM.md",
            "tools/bressloff_spatial_verify.py",
            "tools/test_bressloff_spatial_verify.py",
            "docs/BRESSLOFF_SPATIAL_VERIFY.md",
        ):
            self.assertIn(helper, release.required_124_files())
            self.assertIn(helper, archive)
        for name in release.NEW_124_STUDIES:
            self.assertIn("BRESSLOFF_" + name.replace("-", "_").upper() + ".md", overview)
            report = load(name)
            self.assertEqual(report["model_family"], "bressloff_orientation_hypercolumn")
            self.assertFalse(report["calibration_claim_allowed"])
            self.assertFalse(report["stability_claim_allowed"])

    def test_123_study_contract(self):
        import bressloff_release as release
        self.assertEqual(release.NEW_123_STUDIES, (
            "shape-exchange","transverse-arm","exchange-refinement",
            "exchange-mask","positive-odd-extension","positive-odd-high",
            "positive-odd-refined","positive-odd-endpoint","positive-odd-quadrature",
            "positive-even-high","translation-parity","translation-cubic",
            "translation-weighted","translation-inner","schur-27",
            "translation-27","angular-459","angular-modes-459",
            "angular-budget-459","even-cluster"))

    def test_123_exact_archive_completeness_links_and_metadata(self):
        import bressloff_release as release
        archive = sources()
        self.assertTrue(set(release.required_123_files()).issubset(archive))
        overview = archive["docs/BRESSLOFF_FIGURE38_123.md"].decode()
        self.assertIn("BRESSLOFF_FIGURE38_122.md", overview)
        for href in re.findall(r"\]\(([^)#]+)", overview):
            if href.startswith(("https://", "http://", "#")):
                continue
            archive_name = posixpath.normpath("docs/" + href)
            self.assertIn(archive_name, archive)
        for name in release.NEW_123_STUDIES:
            self.assertIn("BRESSLOFF_" + name.replace("-", "_").upper() + ".md", overview)
            report = load(name)
            self.assertEqual(report["model_family"], "bressloff_orientation_hypercolumn")
            self.assertFalse(report["calibration_claim_allowed"])
            self.assertFalse(report["stability_claim_allowed"])

    def test_122_study_contract(self):
        import bressloff_release as release
        self.assertEqual(release.NEW_122_STUDIES, (
            "hexagon-junction", "gap-extension", "translation-expansion",
            "spatial-459", "spatial-modes-459", "spatial-step-459",
            "spatial-holdout", "junction-angular", "positive-even", "translation-window",
            "translation-refinement"))

    def test_122_exact_archive_completeness_links_and_metadata(self):
        import bressloff_release as release
        archive = sources()
        self.assertTrue(set(release.required_122_files()).issubset(archive))
        overview = archive["docs/BRESSLOFF_FIGURE38_122.md"].decode()
        self.assertIn("BRESSLOFF_FIGURE38_121.md", overview)
        for href in re.findall(r"\]\(([^)#]+)", overview):
            if href.startswith(("https://", "http://", "#")):
                continue
            archive_name = posixpath.normpath("docs/" + href)
            self.assertIn(archive_name, archive)
        for name in NEW_122_STUDIES:
            self.assertIn("BRESSLOFF_" + name.replace("-", "_").upper() + ".md", overview)
            report = load(name)
            self.assertEqual(report["model_family"], "bressloff_orientation_hypercolumn")
            self.assertFalse(report["calibration_claim_allowed"])
            self.assertFalse(report["stability_claim_allowed"])

    def test_122_hexagon_tangent_and_full_translation_plane(self):
        junction = load("hexagon-junction")
        self.assertEqual([case["n"] for case in junction["cases"]], [19, 25])
        for case in junction["cases"]:
            self.assertEqual(len(case["shape_modes"]), 2)
            for mode in case["shape_modes"]:
                self.assertEqual(mode["parity"], "even")
                self.assertLess(mode["residual"], 1e-11)
            outer, inner = case["tangent_pairs"]
            self.assertLess(inner["paired_dot"], -0.999999)
            self.assertLess(inner["centered_residual"], 0.3 * outer["centered_residual"])
        self.assertEqual(len(junction["branches"]), 8)
        for row in junction["branches"]:
            self.assertGreater(row["stationary"]["product"], 0.)
            self.assertGreater(row["critical_subspace_share"], .99999)
            self.assertLess(row["same_gain_equal_residual_5n"], 1e-11)
        zero = load("translation-expansion")["control"]["zero_centered"]
        self.assertLess(zero["exact_full_translation_plane_max_h_residual"], 1e-10)
        self.assertGreater(min(zero["exact_derivative_plane_overlap_singular_values"]), .999999)
        self.assertEqual([r["fraction_of_weak_shift"] for r in zero["controls"]],
                         [0., 1/64, 1/16, 1/4, 1/2, 1.])
        for row in zero["controls"][1:]:
            self.assertGreater(row["actual_first_four"][0], max(row["eigsh_residuals"]))

    def test_122_even_and_odd_use_the_same_states(self):
        anchors = {r["gain"]: r["field_hash"] for r in load("odd-onset")["rows"]
                   if r["source_kind"] == "generated_n25"}
        anchors.update({r["gain"]: r["input"]["sha256"] for r in load("positive-odd")["states"]})
        rows = load("positive-even")["states"]
        self.assertEqual(len(anchors), 12)
        self.assertEqual([r["gain"] for r in rows], sorted(anchors))
        for i, row in enumerate(rows):
            self.assertEqual(row["source"]["sha256"], anchors[row["gain"]])
            self.assertGreater(row["tracked_rates"][0], 1e-6)
            cross = row["independent_shape_crosscheck"]
            self.assertAlmostEqual(row["tracked_rates"][0], cross["rate"], delta=1e-10)
            self.assertGreater(cross["difference_share"], 0.8)
            self.assertLess(cross["finite_difference_residual"], 1e-9)
            self.assertLess(row["tracked_rates"][1], 0.)
            self.assertEqual(row["spectrum_grid"], 3 * (25 if i < 8 else 31))
            self.assertEqual(3 * row["probe_grid"], 5 * row["spectrum_grid"])
            if i:
                match = row["mode_matching"]
                self.assertEqual(sorted(match["permutation"]), list(range(4)))
                self.assertFalse(match["ambiguous"][0])
                self.assertGreater(match["overlaps"][0], .99)
                self.assertEqual(row["tracked_rates"],
                                 [row["spectrum"][j]["rate"] for j in match["permutation"]])
        self.assertEqual(rows[9]["mode_matching"]["permutation"], [0, 1, 3, 2])
        self.assertTrue(rows[9]["mode_matching"]["ambiguous"][2])

    def test_122_gap_repeats_n33_and_checks_angular_order_at_fixed_sampling(self):
        gap = load("gap-extension")
        prior = load("gap-scan")["rows"][-1]
        self.assertEqual(gap["fields"]["33"]["sha256"], prior["field"]["sha256"])
        self.assertEqual([r["n"] for r in gap["rows"]], [33, 39, 45])
        rates = [r["scan"]["third_mode"]["rate"][0] for r in gap["rows"]]
        self.assertAlmostEqual(rates[0], prior["scan"]["third_mode"]["rate"][0], delta=1e-10)
        self.assertGreater(rates[1], max(rates[0], rates[2]))
        for n, order, rate in zip((33, 39, 45), (297, 352, 407), rates):
            audit = gap["response_resampling_sensitivity"][str(n)]
            self.assertEqual(audit["spatial_response_nodes"], 7*n)
            for label, nodes in (("scheduled", order), ("scheduled_plus_50", order + 50)):
                self.assertEqual(audit[label]["angular_order"], nodes)
                self.assertLess(audit[label]["eigen_residual"], 1e-9)
                self.assertAlmostEqual(audit[label]["rate"][0], rate, delta=1e-10)

    def test_122_translation_annuli_and_independent_ray(self):
        study = load("translation-window")
        ray = load("translation-expansion")
        self.assertEqual(study["input"], ray["input"])
        self.assertEqual(study["input"]["sha256"], load("schur-spectrum")["field"]["sha256"])
        control = study["control"]
        self.assertTrue(control["weyl_ordering_satisfied"])
        self.assertLess(control["projected_low_block_max"], control["initial_weyl_rhs"])
        self.assertAlmostEqual(control["multiplier_bounds"]["l3"],
                               ray["control"]["zero_centered"]["third_directional_H_envelope"],
                               delta=1e-12)
        for label in ("spectrum", "window", "gap"):
            path = ROOT / "reports" / f"bressloff-schur-{label}.json"
            digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            self.assertEqual(control["prior_certificate"]["normalized_lf_sha256"][label], digest)
        lower, upper = control["conditional_positive_radii"]["qualifying_union"]
        self.assertEqual((lower, upper), (7e-5, 5e-4))
        end = lower
        for row in sorted(control["annulus_rows"], key=lambda r: r["a"]):
            self.assertTrue(row["positive"])
            self.assertLessEqual(row["a"], end)
            self.assertGreater(row["complement_lower"], 0.)
            self.assertGreater(row["normalized_lower_coefficient"], 0.)
            self.assertGreater(row["tail_tau"], 0.)
            end = max(row["b"], end)
        self.assertEqual(end, upper)
        controls = control["direct_finite_radius_checks"]
        self.assertEqual(len(controls), 14)
        self.assertEqual({row["radius"] for row in controls}, {1e-4, 5e-4})
        for row in controls:
            self.assertGreater(row["actual_first_four"][0], max(row["eigsh_residuals"]))

    def test_122_common_translation_interval(self):
        r = load("translation-refinement")
        c = r["control"]
        base = load("translation-window")["control"]
        self.assertEqual(r["input"]["shape"], [21, 21, 96])
        self.assertEqual(c["aperture_order"], 188)
        self.assertTrue(c["weyl_ordering_satisfied"])
        self.assertLess(c["basis_defect"], 1e-12)
        self.assertLess(c["complement_solve_max_relative_residual"], 2e-10)
        for key, path in r["evidence_paths"].items():
            digest = hashlib.sha256((ROOT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            self.assertEqual(c["evidence"]["normalized_lf_sha256"][key], digest)
        self.assertEqual(r["comparison"]["n15_positive_ranges"],
                         base["conditional_positive_radii"]["qualifying_ranges"])
        self.assertEqual(r["comparison"]["positive_intersection"], [[7e-5, 5e-4]])
        self.assertEqual(len(c["annulus_rows"]), 4)
        self.assertEqual(len(c["geometric_grid_rows"]), 8)
        end = 7e-5
        for row in c["geometric_grid_rows"]:
            self.assertEqual(row["a"], end)
            end = row["b"]
        self.assertEqual(end, 5e-4)
        for row in c["annulus_rows"] + c["geometric_grid_rows"]:
            self.assertTrue(row["positive"])
            self.assertGreater(row["complement_lower"], 0)
            self.assertGreater(row["normalized_lower_coefficient"], 0)
            self.assertEqual(row["floating_margin"], 5e-12)
        self.assertAlmostEqual(c["annulus_rows"][0]["positive_relaxed_curvature"],
                               .00402984594301, delta=1e-10)
        self.assertEqual(len(c["direct_endpoint_checks"]), 4)
        for pair in c["direct_endpoint_checks"]:
            self.assertEqual([x["radius"] for x in pair["checks"]], [1e-4, 5e-4])
            for endpoint in pair["checks"]:
                self.assertGreater(min(endpoint["eigenvalues_first_four"]), 0)
                self.assertLess(endpoint["max_eigsh_residual"], 1e-12)

    def test_122_junction_under_angular_refinement(self):
        study = load("junction-angular")
        prior = load("hexagon-junction")
        expected = {"m48": 48, "m72": 72, "m72-fixed": 72}
        bracket = study["bracket"]
        self.assertEqual(len(study["cases"]), 6)
        for label, m in expected.items():
            pair = [r for r in bracket["signed_shape_rate_check"] if r["label"] == label]
            self.assertEqual([x["shape_rate_sign"] for x in pair], [[-1, -1], [1, 1]])
            for side, endpoint in zip((-1, 1), pair):
                self.assertAlmostEqual(endpoint["excess"], bracket["reference_excess"] + side * 1e-8, delta=1e-15)
                self.assertGreater(min(side * v for v in endpoint["shape_rates"]), 4e-10)
                self.assertLess(endpoint["five_n_eigen_residual_max"], 1e-11)
            cases = [r for r in study["cases"] if r["label"] == label]
            self.assertEqual([r["ratio_target"] for r in cases], [.9975, 1.0025])
            for row in cases:
                control = next(x for x in prior["branches"] if x["n"] == 25 and x["ratio"] == row["ratio_target"])
                self.assertEqual(row["input_branch"]["field"]["sha256"], control["field"]["sha256"])
                self.assertEqual(row["input_branch"]["source_row_excess"], control["excess"])
                self.assertEqual(row["field"]["shape"], [25, 25, m])
                metrics = row["stationary"]
                self.assertGreater(metrics["product"], 1e-6)
                self.assertAlmostEqual(metrics["ratio"], row["ratio_target"], delta=1e-7)
                self.assertLess(max(metrics["residual_3n"], metrics["residual_5n"]), 1e-12)
                self.assertLess(max(metrics["physical_parity"], metrics["fourier_centered_parity"]), 1e-11)
                self.assertLess(row["eigen"]["five_n_eigen_residual_max"], 1e-11)
                growing, decaying = row["eigen"]["shape_rates"]
                self.assertGreater(growing, 0)
                self.assertLess(decaying, 0)

    def test_122_package_names_and_relative_links(self):
        import bressloff_release as release
        lab = release.orientation_lab()
        self.assertIn(b"<html", lab.lower())
        self.assertNotIn(b"<script src=", lab.lower())
        archive = sources()
        overview = archive["docs/BRESSLOFF_FIGURE38_122.md"].decode()
        self.assertNotRegex(overview, r"[A-Za-z]:[\\/]|/Users/|/home/")

    def test_122_field_n423_to_n459_hash_and_independent_residuals(self):
        field = load("spatial-459")
        prior = load("spatial-423")
        self.assertEqual(field["format"], "bressloff-spatial-field-v1")
        self.assertEqual((field["n"], field["m"], field["p"]), (459, 96, 1377))
        self.assertEqual(field["input_sha256"], prior["output_sha256"])
        self.assertEqual(field["fine_diagnostic_p"], 5 * field["n"])
        self.assertTrue(field["stationary_solve_performed"])
        self.assertIsInstance(field["output_sha256"], str)
        self.assertNotEqual(field["output_sha256"], field["input_sha256"])
        for check in ("fresh_map_validation", "fine_residual_diagnostic"):
            self.assertGreaterEqual(field[check]["max"], 0.0)
            self.assertLessEqual(field[check]["max"], 1.0e-12)

    def test_122_n459_modes_bind_field_seeds_vectors_and_transfer_rows(self):
        modes = load("spatial-modes-459")
        field = load("spatial-459")
        step = load("spatial-step-459")
        prior_modes = load("spatial-modes-423")
        self.assertEqual(modes["status"], "assembled")
        self.assertEqual((modes["n"], modes["m"], modes["p"]), (459, 96, 1377))
        for kind in ("first", "neighbor"):
            report = modes[kind]
            pair = report["eigenpair"]
            row = step["rows"][f"459-{kind}"]
            self.assertEqual(report["status"], "converged")
            self.assertTrue(report["output_written"])
            self.assertEqual(report["input"]["sha256"], field["output_sha256"])
            self.assertEqual(report["warm_start"]["sha256"],
                             prior_modes[kind]["eigenpair"]["vector_sha256"])
            self.assertEqual(pair["vector_sha256"], row["vector_sha256"])
            self.assertEqual(row["field_sha256"], field["output_sha256"])
            self.assertEqual(row["rate"], pair["shifted_rate"])
            self.assertEqual(row["n"], 459)
            self.assertEqual(row["m"], 96)
            self.assertEqual(row["transfer"]["n"], 459)
            for key in ("physical_residual", "metric_residual"):
                self.assertGreaterEqual(pair["independent_check"][key], 0.0)
                self.assertLess(pair["independent_check"][key], report["target_residual"])
            residual_keys = ("eigen_residual",) if kind == "first" else (
                "projected_residual", "original_full_unprojected_residual")
            for key in residual_keys:
                self.assertGreaterEqual(pair[key], 0.0)
                self.assertLess(pair[key], report["target_residual"])

    def test_122_n423_controls_and_holdout_lf_hashes_match_measured_step_rates(self):
        import bressloff_spatial_holdout as holdout
        prior = load("spatial-step")
        step = load("spatial-step-459")
        modes = load("spatial-holdout")
        forecast_path = ROOT / "reports" / "bressloff-forecast-score.json"
        backtest_path = ROOT / "reports" / "bressloff-spatial-backtest.json"
        forecast_hash = hashlib.sha256(forecast_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        backtest_hash = hashlib.sha256(backtest_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.assertEqual(modes["source_hashes_lf"]["forecast"], forecast_hash)
        self.assertEqual(modes["source_hashes_lf"]["spatial_backtest"], backtest_hash)
        self.assertEqual(forecast_hash, holdout.FORECAST_LF_SHA256)
        self.assertEqual(backtest_hash, holdout.BACKTEST_LF_SHA256)
        for kind in ("first", "neighbor"):
            old = prior["rows"][f"423-{kind}"]
            current = step["rows"][f"423-{kind}"]
            for key in ("n", "m", "field_sha256", "vector_sha256", "rate", "residual", "radius"):
                self.assertEqual(current[key], old[key])
            self.assertEqual(modes["modes"][kind]["anchor_423"]["rate"], current["rate"])
            self.assertEqual(modes["modes"][kind]["forecasts"]["inverse"]["observed"],
                             step["rows"][f"459-{kind}"]["rate"])

    def test_121_fold_signs_and_normal_form_cross_report(self):
        refinement, angular, normal = self._load_121(
            "fold-refinement", "fold-angular", "fold-normal-form")
        for report in (refinement, angular):
            metrics = report["root_n25"]["metrics"] if "root_n25" in report else report["m72_root"]["metrics"]
            self.assertTrue(metrics["positive_product"])
            self.assertTrue(metrics["x_less_than_y_fold_side"])
            self.assertGreater(metrics["shape"]["rate"], -1.e-10)
        nf = normal["normal_form"]
        self.assertLess(nf["transversality_a"], 0.)
        self.assertGreater(nf["quadratic_b"], 0.)
        self.assertLess(abs(normal["curvature_comparison"]["relative_difference"]), 0.001)
        for label in ("m48_narrow_rows", "m72_narrow_rows", "m72_fixed_old_q_rows"):
            a,b = angular[label]
            self.assertLess(a["shape"]["rate"], -a["shape"]["eigen_residual"])
            self.assertGreater(b["shape"]["rate"], b["shape"]["eigen_residual"])

    def test_121_spectral_windows_and_n21_ritz_bounds(self):
        gap, window, refined = self._load_121(
            "schur-gap", "schur-window", "window-refinement")
        row = next(item for item in gap["rows"] if item.get("n") == 21)
        self.assertEqual(row["ordinary_schur_excluded_modes"], 2)
        self.assertGreater(row["third_generalized_eigenvalue_after_two"],
                           row["ordinary_third_schur_eigenvalue_after_two"])
        self.assertLessEqual(row["three_mode_ritz_upper_bound_full_minus_J"],
                             row["third_generalized_eigenvalue_after_two"])
        self.assertGreater(row["conditional_full_minus_J_lower_bound_after_two"], 0.)
        for report in (window, refined):
            control = report["control"]
            self.assertTrue(control["certificate"]["weyl_ordering"])
            self.assertGreater(control["certificate"]["complement_lower"], 0.)
            self.assertGreater(control["ordinary_eigenvalues_first_four"][2],
                               control["ordinary_eigenvalues_first_four"][1])
        self.assertEqual(refined["control"]["n"], 21)

    def test_121_action_forecast_inputs_and_archive_completeness(self):
        import bressloff_release as release
        gap, backtest = self._load_121("schur-gap", "spatial-backtest")
        for row in gap["rows"]:
            self.assertLessEqual(row["error_budget"]["action_error"],
                                 row["error_budget"]["combined"])
            self.assertGreaterEqual(row["three_mode_ritz_rank"], 3.)
        self.assertFalse(backtest["metadata"]["future_data_read"])
        self.assertIn("first", backtest["frozen_1_20_predictions"])
        self.assertIn("neighbor", backtest["frozen_1_20_predictions"])
        forecasts = load("forecast-score")
        for label in ("first","neighbor"):
            old = load("spatial-step")["forecast"][label]
            actual = forecasts["modes"][label]["targets"]["423"]
            self.assertEqual(len(actual["forecasts"]),7)
            self.assertEqual(actual["observed"], old["observed"])
            inv = actual["forecasts"]["inverse"]
            self.assertAlmostEqual(inv["estimate"],old["predicted"],delta=1e-18)
            self.assertLess(inv["relative_absolute_miss"],.001)
            self.assertFalse(inv["compatible_with_data_radius"])
        self.assertEqual(forecasts["untested_targets"],[459])
        scan = load("gap-scan")["rows"]
        self.assertEqual([r["n"] for r in scan],[21,27,33])
        for r in scan:
            self.assertGreater(r["field"]["correction_iterations"],0)
            self.assertGreater(min(r["scan"]["translation_plane_principal_cosines"]),.999999)
        for r,study in zip(gap["rows"], ("schur-spectrum","schur-refinement")):
            self.assertEqual(r["schur_eigenvalues"],load(study)["sectors"]["zero"]["eigenvalues"])
        e21 = scan[0]["scan"]["eigenpairs"][2]["rate"][0]
        self.assertLess(gap["rows"][1]["conditional_full_minus_J_lower_bound_after_two"],e21)
        self.assertLess(e21,gap["rows"][1]["three_mode_ritz_upper_bound_full_minus_J"])
        archive = sources()
        self.assertTrue(set(release.required_121_files()).issubset(archive))
        overview = archive["docs/BRESSLOFF_FIGURE38_121.md"].decode()
        for name in release.NEW_121_STUDIES:
            record = load(name)
            self.assertFalse(record["stability_claim_allowed"])
            self.assertFalse(record["calibration_claim_allowed"])
            self.assertIn("BRESSLOFF_"+name.replace("-","_").upper()+".md",overview)

    def test_120_rate_provenance(self):
        import bressloff_spatial_step as step
        modes = load("spatial-modes-423")
        self.assertFalse(modes["cross_budget"]["integration_included"])
        for key in step.MODES:
            self.assertIn("--max-seconds 7200",modes[key]["reproducible_cli"])
        doc = load("spatial-step")
        self.assertEqual(doc["benchmark"],.001)
        self.assertEqual(len(doc["rows"]),6)
        self.assertEqual(len(doc["changes"]),4)
        predictions = step.frozen_predictions()
        for mode in step.MODES:
            self.assertEqual(doc["forecast"][mode],
                             step.score(predictions[mode],doc["rows"][f"423-{mode}"]))
            for n in step.GRIDS:
                key = f"{n}-{mode}"
                row = doc["rows"][key]
                item, _ = step.input_for(n,mode)
                for col in ("rate","n","m","residual","field_sha256","vector_sha256"):
                    self.assertEqual(row[col],item[col])
                if n == 351:
                    continue
                entry = doc["changes"][key]
                self.assertEqual(entry["comparison"],step.compare(doc["rows"][f"{n-36}-{mode}"],row))
                v = entry["motion"]
                self.assertAlmostEqual(2.-2.*v["absolute_cosine"], v["squared_change"],places=10)
                self.assertAlmostEqual(v["shell_norm"]**2+v["retained_change_norm"]**2,
                                       v["squared_change"],places=13)

    def test_120_branch_seed_checks(self):
        study = load("branch-zero")
        self.assertTrue(study["archived_comparison"]["all_brackets_consistent"])
        self.assertEqual(len(study["input_seed_descriptors"]),6)
        candidate = study["candidate_zero"]
        self.assertLess(candidate["left_slope"],0.)
        self.assertGreater(candidate["right_slope"],0.)
        result = study["quadratic_refinement"]
        self.assertTrue(all(result["orbit_gap"]["upper"] < r["orbit_gap"]["lower"]
                            for r in study["continuation_rows"]))
        for r in study["continuation_rows"] + [result]:
            self.assertGreater(r["orbit_gap"]["lower"],.42)
            for side in ("positive","switched"):
                for factor in (5,7):
                    self.assertLess(r[side][f"independent_residual_{factor}n"],1.e-12)
        self.assertFalse(study["crossing_assessment"]["nontranslation_eigenvalue_zero_verified"])

    def test_120_matched_odd_modes(self):
        a = load("odd-onset")["rows"]
        b = load("positive-odd")["states"]
        self.assertEqual(len(a),9)
        self.assertEqual(len(b),4)
        for row in a:
            self.assertGreater(row["x"],row["y"])
            self.assertLess(max(row["full_unprojected_unshifted_residuals"]),1.e-9)
            self.assertLess(max(row["translation_nulls"]),1.e-10)
            self.assertLess(row["rates"][0],0.)
        for row in b:
            s = row["spectrum"]
            self.assertEqual(s["translation_basis_rank"],2)
            self.assertLess(max(s["translation_null_jacobian_residual_l2"]),1.e-10)
            self.assertLess(s["closest_to_zero_nontranslation"]["rate"],0.)
        self.assertEqual(a[-1]["gain"],b[0]["gain"])
        control = b[0]["spectrum"]["closest_to_zero_nontranslation"]["rate"]
        self.assertAlmostEqual(a[-1]["rates"][0],control,delta=1.e-10)

    def test_120_coupled_spectra(self):
        from bressloff_angular_rate import SHIFT
        from bressloff_continuum import schedule
        reference = load("schur-reference")
        for row in reference["rows"]:
            for key in ("zero","weak"):
                counts = row[key+"_shift_inertia"]
                for sign in ("positive","negative","near_zero"):
                    self.assertEqual(counts["full"][sign],counts["high"][sign]+counts["schur"][sign])
                self.assertLess(row[f"active_schur_crosscheck_{key}_relative"],3e-8)
        for name,n in (("schur-spectrum",15),("schur-refinement",21)):
            doc = load(name)
            if n==15:
                self.assertEqual(doc["initial_sha256"],load("schur-action")["correction"]["corrected_field_sha256"])
            else:
                self.assertEqual(doc["initial_sha256"],load("cross-budget")["rows"]["243-96-first"]["field_sha256"])
                history = doc["correction"]["residual_rows"]
                self.assertGreater(doc["correction_steps"],0)
                self.assertEqual(len(history),1+doc["correction_steps"])
                self.assertEqual(history[-1]["max"],doc["stationary_max_and_rms"]["5"]["max"])
                for i,(before,after) in enumerate(zip(history,history[1:])):
                    self.assertEqual(before["iteration"],i)
                    self.assertTrue(before["accepted"])
                    self.assertLess(after["rms"],before["rms"])
            for factor in ("5","7"):
                self.assertLess(doc["stationary_max_and_rms"][factor]["max"],1.e-12)
            for label, shift in (("zero",[0.,0.]), ("weak",list(SHIFT))):
                sector = doc["sectors"][label]
                self.assertEqual(sector["shift"],shift)
                self.assertEqual(sector["nodes"],schedule(doc["q"],n)["nodes"])
                self.assertEqual((sector["n"],sector["m"],sector["p"]),(n,96,5*n))
                self.assertLess(sector["physical_relative_error"],1e-11)
                self.assertGreater(sector["complementary_block"]["coercivity"],0.)
                values = sector["eigenvalues"]
                self.assertEqual(len(values),2*n*n)
                self.assertEqual(values,sorted(values))
                radius = sector["estimated_error"]
                self.assertEqual(sector["positive"],sum(v>radius for v in values))
                self.assertEqual(sector["negative"],sum(v< -radius for v in values))
                self.assertEqual(sector["unresolved"],sum(abs(v)<=radius for v in values))
                self.assertEqual(sector["negative"],0)
                self.assertEqual(sector["unresolved"],2 if label=="zero" else 0)
                if label=="zero":
                    self.assertGreater(min(sector["translation_overlap_squared_first_four"][:2]),.99999)

    def test_119_snapshot_contents(self):
        import bressloff_release as release
        import posixpath
        archive = sources()
        for path in release.required_119_files():
            self.assertIn(path, archive)
            self.assertNotRegex(archive[path],rb"(?i)(?:[A-Z]:[\\/](?:Users|Work)|/Users/\w|/home/\w)")
        overview = archive["docs/BRESSLOFF_FIGURE38_119.md"].decode()
        for name in release.NEW_119_STUDIES:
            data = load(name)
            self.assertEqual(data["model_family"],"bressloff_orientation_hypercolumn")
            self.assertEqual(data["source_key"],"bressloff-2001")
            self.assertIs(data["calibration_claim_allowed"],False)
            for key in ("public_claim_level","rights_status","implementation_status","reproducible_cli"):
                self.assertTrue(data[key])
            self.assertNotRegex(data["implementation_status"],r"pending|placeholder|running")
            self.assertIn("BRESSLOFF_"+name.replace("-","_").upper()+".md",overview)
        for link in re.findall(r"\]\(([^)]+)\)",overview):
            if not link.startswith(("https://","#")):
                self.assertIn(posixpath.normpath("docs/"+link.split("#")[0]),archive)

    def test_119_crossed_rates_and_fields(self):
        import bressloff_cross_budget as b
        r = load("cross-budget")
        self.assertEqual(r,b.assemble(r["rows"]))
        self.assertIs(r["stability_claim_allowed"],False)
        self.assertEqual(r["benchmark"],.001)
        self.assertEqual(len(r["rows"]),12)
        self.assertEqual(r["comparisons"]["angular_243"],load("refinement-budget")["comparisons"]["angular"])
        for f,prior in [("angular-279","angular-120"),("spatial-387","spatial-351")]:
            field = load(f)
            self.assertLessEqual(field["fresh_map_validation"]["max"],1.e-12)
            if f.startswith("angular"):
                self.assertEqual(field["aperture_nodes"],2617)
                self.assertEqual(field["comparison"]["sha256"],load(prior)["output_sha256"])
                self.assertEqual(field["input"]["sha256"],r["rows"]["279-96-first"]["field_sha256"])
                fine = field["five_n_check"]["fresh_map_validation"]
            else:
                self.assertEqual(field["input_sha256"],load(prior)["output_sha256"])
                fine = field["fine_residual_diagnostic"]
            self.assertLessEqual(fine["max"],1.e-12)
        for mode in b.MODES:
            for label in ("387-96","279-120"):
                row = r["rows"][label+"-"+mode]
                self.assertLess(row["rate"]+row["radius"],0.)
                self.assertLessEqual(row["residual"],row["radius"])

    def test_118_snapshot_contents(self):
        import bressloff_release as release
        import posixpath
        archive = sources()
        for path in release.required_118_files():
            self.assertIn(path, archive)
            self.assertNotRegex(archive[path],rb"(?i)(?:[A-Z]:[\\/](?:Users|Work)|/Users/\w|/home/\w)")
        overview = archive["docs/BRESSLOFF_FIGURE38_118.md"].decode()
        for name in release.NEW_118_STUDIES:
            data = load(name)
            self.assertEqual(data["model_family"],"bressloff_orientation_hypercolumn")
            self.assertEqual(data["source_key"],"bressloff-2001")
            self.assertIs(data["calibration_claim_allowed"],False)
            for key in ("public_claim_level","rights_status","implementation_status"):
                self.assertTrue(data[key])
            self.assertNotRegex(data["implementation_status"],r"pending|placeholder|running")
            self.assertIn("BRESSLOFF_"+name.replace("-","_").upper()+".md",overview)
        for link in re.findall(r"\]\(([^)]+)\)",overview):
            if not link.startswith(("https://","#")):
                self.assertIn(posixpath.normpath("docs/"+link.split("#")[0]),archive)

    def test_117_snapshot_contents(self):
        import bressloff_release as release
        import posixpath
        archive = sources()
        for path in release.required_117_files():
            self.assertIn(path, archive)
            self.assertNotRegex(archive[path],rb"(?i)(?:[A-Z]:[\\/](?:Users|Work)|/Users/\w|/home/\w)")
        overview = archive["docs/BRESSLOFF_FIGURE38_117.md"].decode()
        for name in release.NEW_117_STUDIES:
            data = load(name)
            self.assertEqual(data["model_family"],"bressloff_orientation_hypercolumn")
            self.assertEqual(data["source_key"],"bressloff-2001")
            self.assertIs(data["calibration_claim_allowed"],False)
            for key in ("public_claim_level","rights_status","implementation_status"):
                self.assertTrue(data[key])
            self.assertNotRegex(data["implementation_status"],r"pending|placeholder|running")
            self.assertIn("BRESSLOFF_"+name.replace("-","_").upper()+".md",overview)
        for link in re.findall(r"\]\(([^)]+)\)",overview):
            if not link.startswith(("https://","#")):
                self.assertIn(posixpath.normpath("docs/"+link.split("#")[0]),archive)

    def test_117_rank_reduction_and_frozen_trial(self):
        import bressloff_rank_reduction as reduction
        import bressloff_omitted_modes as omitted
        bound = load("rank-reduction")
        self.assertEqual(bound, reduction.run())
        self.assertEqual(bound["dimension_limit"], 4676)
        self.assertGreater(bound["uniform_margin"], 0)
        frozen = load("omitted-modes")
        original = load("rate-budget")
        self.assertEqual(frozen["shift"],original["shift"])
        self.assertLess(frozen["mu"],bound["mu_upper"])
        self.assertGreater(frozen["local_minus_projection_min"],-.634)
        self.assertEqual(sorted(r["n"] for r in frozen["rows"]),[243,279])
        for r in frozen["rows"]:
            src, = (x for x in original["rows"] if x["n"] == r["n"])
            self.assertEqual(src["field_sha256"],r["field_sha256"])
            self.assertEqual(src["vector_sha256"],r["vector_sha256"])
            self.assertEqual(r["p"],7*r["n"])
            self.assertGreater(src["schur"]["lower"],0)
            tail = omitted.lower_energy_contribution(r["high_norm_sampled"],r["first_norm_sampled"],r["alias_allowance"])
            self.assertEqual(tail,r["high_connectivity_lower"])
            self.assertEqual(r["retained_energy_upper"]-frozen["mu"]*tail,r["restored_energy_upper"])
            self.assertLess(r["restored_energy_upper"],0.)
        self.assertFalse(frozen["stability_claim_allowed"])

    def test_116_offline_contents(self):
        import bressloff_release as release
        import posixpath
        archive=sources()
        for path in release.required_116_files():
            self.assertIn(path, archive)
            self.assertNotRegex(archive[path],rb"(?i)(?:[A-Z]:[\\/](?:Users|Work)|/Users/\w|/home/\w)")
        for name in release.NEW_116_STUDIES:
            data=load(name)
            self.assertEqual(data["model_family"],"bressloff_orientation_hypercolumn")
            self.assertEqual(data["source_key"],"bressloff-2001")
            self.assertIs(data["calibration_claim_allowed"],False)
            for key in ("public_claim_level","rights_status","implementation_status"):
                self.assertTrue(data[key])
            self.assertNotRegex(str(data.get("status","")),r"blocked|pending|running")
        overview=archive["docs/BRESSLOFF_FIGURE38_116.md"].decode()
        for name in release.NEW_116_STUDIES:
            self.assertIn("BRESSLOFF_"+name.replace("-","_").upper()+".md",overview)
        for link in re.findall(r"\]\(([^)]+)\)",overview):
            if not link.startswith(("https://","#")):
                self.assertIn(posixpath.normpath("docs/"+link.split("#")[0]),archive)

    def test_116_rate_intervals_and_schur_projections(self):
        target = load("rate-budget")
        self.assertEqual(target["benchmark"], .001)
        self.assertGreater(target["continuous_integrals"]["relative_interval"][0], .001)
        for row, suffix in zip(target["rows"], ("", "-fine")):
            n = row["n"]
            tight = load("angular-polish")["runs"][str(n)]
            alt = load("angular-neighbor"+suffix)
            self.assertEqual(tight["vector_sha256"], row["vector_sha256"])
            self.assertEqual(tight["field_sha256"], alt["input"]["sha256"])
            self.assertEqual(tight["warm_sha256"], alt["saved_mode"]["sha256"])
            self.assertEqual(alt["shift"], target["shift"])
            self.assertEqual(alt["n"], n)
            self.assertEqual(alt["status"], "converged")
            pair = alt["eigenpair"]
            check = pair["independent_check"]
            self.assertLess(pair["d_weighted_orthogonality"], 1e-12)
            self.assertAlmostEqual(check["physical_residual"], pair["original_full_unprojected_residual"], delta=1e-12)
            self.assertLess(pair["shifted_rate"] + check["metric_residual"], row["rate"] - row["metric_residual"])
            self.assertLess(row["rate"] + row["transfer"]["total_radius"], 0.)
            self.assertLess(row["from_48_sampled"]["relative_interval"][1], .001)
            self.assertGreater(row["schur"]["lower"], 0.)
            self.assertLess(row["schur"]["penalty"], row["schur"]["scalar_penalty"])
        for row in load("schur-modes")["rows"]:
            plane = row["translation_plane"]
            self.assertEqual(plane["dimension"], 2)
            self.assertLess(plane["relative_skew"], 1.e-12)
            self.assertGreater(min(plane["lower"]), 0.)
            self.assertLess(plane["max_cost"], plane["scalar_max_cost"])
            self.assertTrue(all(x <= y for x,y in zip(plane["lower"],plane["upper"])))
        for row in load("schur-positive")["rows"]:
            for channel in row["orientation_rows"]:
                self.assertLess(channel["reduced_form_rayleigh_upper_bound"], 0.)

    def test_116_growing_mode_bridge(self):
        states = load("switched-modes")["states"]
        bridge = load("mode-bridge")["evidence"]
        self.assertEqual(states[-1]["field"]["sha256"], bridge["inputs"]["n25"]["sha256"])
        self.assertEqual(states[-1]["gain"], bridge["inputs"]["n25"]["gain"])
        for i, state in enumerate(states):
            pair = state["eigenpairs_3n"]
            self.assertGreater(pair["rates"][0], pair["eigen_residuals_slope_metric"][0])
            self.assertLess(pair["translation_overlap_squared"][0],1e-12)
            if i:
                self.assertTrue(.99 < pair["mode_overlap_to_previous"][0][0] <= 1.+1.e-12)
        self.assertEqual([x["gain"] for x in bridge["bridge"]], [.0875,.0925,.09625,.10])
        for x in bridge["bridge"]:
            self.assertEqual(x["solver"]["status"], "converged")
            self.assertGreater(x["eigen_5n"]["quotient"], x["eigen_5n"]["metric_residual"])
            self.assertGreater(x["mode_overlap_to_previous_3n_same_metric"], .9)
            for checks in x["physical_checks"].values():
                self.assertLess(max(checks.values()),1.e-10)
        self.assertLess(bridge["comparison"]["endpoint_vs_last_bridge_translation_distance"]["relative_distance"],1.e-7)

    def test_116_guarded_same_gain_comparisons(self):
        extension = load("matched-extension")
        forward = load("switched-forward")
        matched = load("matched-forward")
        self.assertTrue(matched["verified_endpoint"])
        self.assertEqual(extension["saved_endpoint"]["sha256"], matched["inputs"]["reverse_endpoint_sha256"])
        self.assertEqual(forward["steps"][25]["attained_gain"], matched["inputs"]["target_gain"])
        self.assertGreaterEqual(forward["steps"][-1]["attained_gain"], forward["target_gain"])
        for step in forward["steps"]:
            self.assertEqual(step["status"], "converged")
            self.assertTrue(step["guard"]["passed"])
            for name in ("residual_5n", "residual_7n"):
                self.assertLess(step["residuals"][name], 1e-10)
        orbits = load("orbit-distance")["comparisons"]
        self.assertEqual(orbits[1]["reverse_sha256"], extension["saved_endpoint"]["sha256"])
        self.assertEqual(orbits[1]["gain"], forward["start_gain"])
        for orbit in orbits + [matched["orbit_distance_1024"]]:
            self.assertEqual(len(orbit["symmetries"]), 12)
            for bound in ["lower","upper"]:
                self.assertEqual(orbit["global_"+bound], min(x["relative_distance_"+bound] for x in orbit["symmetries"]))
            self.assertGreater(orbit["global_lower"], .5)
            self.assertLessEqual(orbit["global_lower"], orbit["global_upper"])
            self.assertLess(orbit["global_upper"]-orbit["global_lower"], .0001)

    def test_116_integration_bound(self):
        rows=load("mode-transfer")["rows"]
        self.assertEqual([r["n"] for r in rows],[243,279])
        for row, name in zip(rows, ("angular-krylov","angular-krylov-fine")):
            prior=load(name)
            self.assertEqual(prior["input"]["sha256"],row["field_sha256"])
            self.assertEqual(prior["eigenpair"]["vector_sha256"],row["vector_sha256"])
            self.assertLess(row["max_imaginary_bound"],1.4)
            self.assertLess(row["integration_radius_only"],5e-12)
            self.assertLess(row["original_metric_residual"],row["transferred_radius"])
            self.assertLess(row["transferred_radius"],abs(row["rate"]))

    def test_115_source_and_evidence(self):
        import bressloff_release as release
        archive=sources()
        self.assertTrue(set(release.required_115_files()).issubset(archive))
        for study in release.NEW_115_STUDIES + ("angular-krylov-fine",):
            row=load(study)
            self.assertEqual(row["model_family"],"bressloff_orientation_hypercolumn")
            self.assertEqual(row["source_key"],"bressloff-2001")
            self.assertFalse(row["calibration_claim_allowed"])
            for key in ("public_claim_level","rights_status","implementation_status"):
                self.assertTrue(row[key])
            self.assertNotIn(row.get("status"),("pending_generation","blocked_missing_atomic_96_input"))
        for path in release.required_115_files():
            self.assertNotRegex(archive[path],rb"(?i)(?:[A-Z]:[\\/](?:Users|Work)|/Users/\w|/home/\w)")

    def test_115_summary_links_resolve(self):
        import posixpath
        archive=sources()
        overview=archive["docs/BRESSLOFF_FIGURE38_115.md"].decode()
        links=re.findall(r"\]\(([^)]+)\)",overview)
        self.assertGreaterEqual(len(links),9)
        for link in links:
            if not link.startswith(("https://","#")):
                self.assertIn(posixpath.normpath("docs/"+link.split("#")[0]),archive)

    def test_115_identical_switched_state_and_positive_mode(self):
        arc, growth, pairs, refined = [load("switched-"+s) for s in ("arc","growth","eigenpair","refined")]
        self.assertEqual(len(arc["replay_steps"]),17)
        self.assertEqual(arc["arc_steps"][0]["status"],"converged")
        for study in (growth,pairs):
            self.assertEqual(study["field"]["sha256"],arc["endpoint"]["sha256"])
            self.assertEqual(study["excess"],0.10)
        self.assertEqual(len(refined["steps"]),5)
        for step in refined["steps"]:
            self.assertTrue(step["guard"]["passed"])
            self.assertGreater(step["gain_delta"],0)
            self.assertLess(max(step["residuals"].values()),1e-10)
            self.assertLess(max(map(abs,step["defects"].values())),1e-10)
        self.assertEqual(refined["saved_last_verified"]["gain"],refined["steps"][-1]["attained_gain"])
        self.assertGreater(pairs["eigenpairs"]["cross_resolution_metric_overlap"],.99999999)
        for row,key in zip(growth["rows"],("three_n","five_n")):
            pair=pairs["eigenpairs"][key]
            self.assertEqual(pair["response_grid"],row["response_grid"])
            witness=row["leading"]["ritz_rate"]
            rate=pair["rate_after_one_identity_subtraction"]
            self.assertGreater(witness,0)
            self.assertAlmostEqual(rate, pair["arpack_eigenvalue_of_J_plus_I"][0]-1)
            self.assertLess(abs(rate-witness),1e-7)
            for name in ("eigen_residual_euclidean","eigen_residual_slope_metric","finite_difference_rayleigh_error"):
                self.assertLess(pair[name],1e-9)

    def test_115_matched_fields_and_shift_conventions(self):
        fields,waves,sampling,trial = [load("angular-"+s) for s in ("fields","waves","sampling","rate")]
        self.assertTrue(fields["pair_comparison"]["triangle_comparison"]["within_range"])
        self.assertTrue(waves["spatial_243_to_279"]["within"])
        self.assertAlmostEqual(fields["pair_comparison"]["relative_rms"],
                               waves["spatial_243_to_279"]["field"],places=14)
        self.assertEqual(sampling["field_sha256"],waves["source_sha256"]["243"])
        self.assertEqual([r["n"] for r in trial["rows"]],[243,279])
        for i,suffix in enumerate(("","-fine")):
            result=load("angular-krylov"+suffix)
            n=(243,279)[i]
            self.assertEqual(result["n"],n)
            self.assertEqual(result["shift"],trial["shift"])
            for digest in (fields["rows"][i]["field_sha256"],trial["rows"][i]["source_sha256"],
                           result["input"]["sha256"]):
                self.assertEqual(digest,waves["source_sha256"][str(n)])
            self.assertEqual(result["identity_shift"],2.)
            self.assertEqual(result["status"],"converged")
            pair=result["eigenpair"]
            rate=pair["shifted_rate"]
            self.assertAlmostEqual(rate,pair["eigenvalue_two_I_plus_J"][0]-2,places=14)
            check=pair["independent_check"]
            self.assertAlmostEqual(pair["eigen_residual"],check["physical_residual"],places=12)
            self.assertLess(abs(rate-check["metric_quotient"][0]),check["metric_residual"])
            self.assertLess(check["metric_residual"],abs(rate))
            self.assertLess(rate,0.)

    def test_self_contained_lab(self):
        from bressloff_release import orientation_lab
        page=orientation_lab().decode()
        self.assertNotRegex(page,r"<script[^>]*src=|href=.style.css")
        self.assertEqual(page.count("<script>"),3)
        for file in ("model.js","gpu.js","app.js"):
            self.assertIn((ROOT/"viewer"/"orientation-gpu"/file).read_text(encoding="utf-8"),page)

    def test_manuscript_table(self):
        paper=(ROOT/"manuscript"/"paper-I.tex").read_text(encoding="utf-8")
        data=[r for r in load("scaling")["rows"] if r["n"]==33]
        self.assertEqual(len(data),15)
        for b in sorted({r["bias"] for r in data}):
            ratios={(r["kind"],r["kernel"]):r["ratio"] for r in data if r["bias"]==b}
            values=[ratios[k] for k in (("even","finite"),("even","wrapped"),("bulk","finite"))]
            self.assertIn(f"{b:.6f} & "+" & ".join(f"{r:.4f}" for r in values),paper)

    def test_endpoint_in_source_package(self):
        self.assertIn("endpoint",STUDIES)
        self.assertIn("paths",STUDIES)
        self.assertIn("arc",STUDIES)
        self.assertIn("arc-grid",STUDIES)
        self.assertIn("arc-refinement",STUDIES)
        self.assertIn("arc-stability",STUDIES)
        self.assertIn("arc-mirror",STUDIES)
        self.assertIn("arc-turn99",STUDIES)
        self.assertIn("oversample",STUDIES)
        self.assertIn("oversample-stability",STUDIES)
        self.assertIn("bandwidth",STUDIES)
        self.assertIn("bandwidth-stability",STUDIES)
        self.assertIn("double",STUDIES)
        self.assertIn("sectors",STUDIES)
        self.assertIn("longwave",STUDIES)
        self.assertIn("translations",STUDIES)
        self.assertIn("orientation-stability",STUDIES)
        for study in ("gaps","neutrality","spatial-rates","figure38","filter"):
            self.assertIn(study,STUDIES)
        for study in ("continuum","closure","connection","annulus","guard","joint",
                      "crosscheck","aperture","aperture-runs","triad","scaling","wider"):
            self.assertIn(study,STUDIES)

    def test_figure38_followup_manifest(self):
        completed=("phase-bridge","roll-bridge","odd-switch","tail-control",
                   "resolvent","tail-trial")
        self.assertTrue(all(study in STUDIES for study in completed))
        archive = set(sources())
        for study in completed:
            report=ROOT/"reports"/f"bressloff-{study}.json"
            self.assertTrue(report.is_file())
            self.assertFalse(json.loads(report.read_bytes()).get("calibration_claim_allowed",False))
            self.assertIn(report.relative_to(ROOT).as_posix(), archive)

    def test_114_completed_reports_metadata(self):
        for study in NEW_114_STUDIES:
            path=ROOT/"reports"/f"bressloff-{study}.json"
            self.assertTrue(path.is_file(), path.as_posix())
            report=json.loads(path.read_bytes())
            for key in ("model_family","source_key","implementation_status",
                        "public_claim_level","rights_status"):
                self.assertIsInstance(report.get(key),str)
                self.assertTrue(report[key])
            self.assertEqual(report["model_family"],"bressloff_orientation_hypercolumn")
            self.assertEqual(report["source_key"],"bressloff-2001")
            self.assertFalse(report["calibration_claim_allowed"])
            self.assertRegex(report["public_claim_level"].lower(),
                             r"bounded|conditional|finite|sampled")

    def test_114_required_files_exist_and_are_in_source_set(self):
        self.assertEqual(missing_required_files(), (),
                         "pending 1.14 files: " + ", ".join(missing_required_files()))
        archive=set(sources())
        for name in required_114_files():
            self.assertIn(name, archive)
        readme=(ROOT/"tools"/"bressloff_release.py").read_text(encoding="utf-8")
        self.assertIn("docs/BRESSLOFF_FIGURE38_114.md", readme)
        self.assertNotIn("Bressloff-reproduction-1.13.html", readme)
        self.assertNotRegex(readme, r"[A-Za-z]:[\\/]|/Users/|/home/|private/")

    def test_114_summary_links_resolve_in_archive(self):
        import posixpath
        files=sources()
        overview=files["docs/BRESSLOFF_FIGURE38_114.md"].decode()
        links=re.findall(r"\]\(([^)]+)\)",overview)
        self.assertGreater(len(links),20)
        for link in links:
            if not link.startswith(("https://","#")):
                self.assertIn(posixpath.normpath("docs/"+link.split("#")[0]),files)

    def test_114_endpoint_keeps_all_three_waves_under_refinement(self):
        data=load("odd-endpoint")
        for row in [data["endpoint"],data["n39_dealiased_check"]]:
            self.assertEqual(row["excess"],0.10)
            self.assertEqual(row["status"],"converged")
            for key in ("residual_p5n","independent_residual_p5n","residual_7n","translation_residual"):
                self.assertLessEqual(row[key],1.e-10)
            self.assertGreater(min(row["amplitude_magnitudes"]),0.1)
            self.assertAlmostEqual(row["invariant_product_phase"],-1.5783,delta=0.0002)

    def test_114_modal_distance_normalization(self):
        import numpy as np
        from bressloff_oversample import b
        h=b.Hexagon("even",45,48)
        waves=np.vstack([h.waves,h.waves.conj()])
        gram=waves @ waves.conj().T / waves.shape[1]
        np.testing.assert_allclose(gram,np.eye(6),atol=1.e-12,rtol=0.)

    def test_114_matched_states_remain_distinct(self):
        import math
        comparison=load("odd-compare")
        self.assertEqual(comparison["retained_grid"],45)
        self.assertEqual(sorted(row["target_excess"] for row in comparison["rows"]),[.06,.08,.10])
        for row in comparison["rows"]:
            self.assertTrue(row["same_gain"] and row["same_resolution"])
            self.assertEqual(row["target_excess"],row["attained_excess"])
            self.assertTrue(row["branch_identity_guard"]["passed"])
            previous=row["seed_gain"]
            for step in row["gain_history"]:
                self.assertLessEqual(abs(previous-step["requested_excess"]),.001000001)
                self.assertGreater(step["branch_min_magnitude"],.05)
                self.assertLess(abs(step["branch_invariant_phase"]+1.578),.01)
                self.assertLessEqual(step["residual_5n"],1.e-10)
                previous=step["requested_excess"]
            self.assertEqual(previous,row["target_excess"])
            ref=row["reverse_loaded_metrics"]
            odd=row["odd_metrics"]
            self.assertLess(abs(ref["invariant_product_phase"]),1.e-10)
            for metric in (ref,odd):
                for key in ("residual_3n","residual_5n","independent_residual_3n"):
                    self.assertLessEqual(metric[key],1.e-10)
            bound=math.sqrt(2)*math.dist(odd["amplitude_magnitudes_sorted"],
                                         ref["amplitude_magnitudes_sorted"])/ref["rms"]
            self.assertAlmostEqual(bound,odd["projector_relative_lower_bound"],places=12)
            self.assertGreater(bound,.48)

    def test_followup_doc_is_relative_and_scope_limited(self):
        doc=(ROOT/"docs"/"BRESSLOFF_FIGURE38_FOLLOWUP.md").read_text(encoding="utf-8")
        for link in ("BRESSLOFF_CONNECTION.md","BRESSLOFF_PHASE_BRIDGE.md",
                     "BRESSLOFF_ROLL_BRIDGE.md","BRESSLOFF_ODD_SWITCH.md",
                     "BRESSLOFF_TAIL_CONTROL.md","BRESSLOFF_RESOLVENT.md",
                     "BRESSLOFF_TAIL_TRIAL.md"):
            self.assertIn(f"]({link})",doc)
        self.assertNotRegex(doc,r"[A-Za-z]:[\\/]|/Users/|/home/")
        self.assertIn("open questions",doc.lower())

    def test_export(self):
        page=bundle().decode()
        self.assertNotIn("script src=",page)
        self.assertNotIn("private/",page)
        self.assertNotIn("index.html",page)
        data=json.loads(re.search('id="atlasData">(.+?)</script>',page).group(1))
        main,late,geometry,wide,stability,extended,bridge,squares,match,period,episodes,rates,competition,oblique=data[:14]
        alignment,third,retinal,editions,exchange=data[14:19]
        self.assertIn('id="hexTable"',page)
        self.assertIn('id="rectanglePlot"',page)
        for png in [editions["journal_33b_png"],editions["author_fit"]["34b"]["preview_png"]]:
            self.assertTrue(base64.b64decode(png,validate=True).startswith(b"\x89PNG"))
        hexagon,rectangle=data[19:21]
        center,basin,multicell,bias,continuation,angular,periodic=data[21:28]
        first,curvature,beyond,roll_limit=data[28:]
        self.assertEqual([r["first"] for r in first["fields"]],[91,63])
        self.assertEqual(len(curvature["rows"]),4)
        self.assertGreaterEqual(len(beyond["tracks"]),3)
        self.assertGreater(len(roll_limit["rows"]),4)
        self.assertIn('id="directionPlot"',page)
        self.assertIn('id="beyondTable"',page)
        self.assertIn('id="rollLimitTable"',page)
        self.assertEqual(len(angular["rows"]),16)
        self.assertEqual(len(periodic["rows"]),54)
        self.assertIn('id="angularTable"',page)
        self.assertIn('id="periodicTable"',page)
        for element in ("centerPlot","centerMetric","basinTable","fieldRatio","growthTable","biasTable","branchTable"):
            self.assertIn(f'id="{element}"',page)
        self.assertEqual(len(center["model"]["panels"]),16)
        self.assertEqual(sum(r["images"] for r in center["studies"].values()),763)
        self.assertEqual(sum(len(t["runs"]) for t in basin["trials"]),84)
        self.assertEqual([f["ratio"] for f in multicell["fields"]],[.25,.5])
        self.assertEqual(len(bias["crossings"]),16)
        self.assertEqual({t["kind"] for t in continuation["tracks"]},{"even","bulk"})
        self.assertEqual(len(hexagon["crossings"]),6)
        for r in hexagon["crossings"]:
            self.assertLess(abs(r["leading_rate"]),1.e-8)
        finite=[r for r in rectangle["rows"] if r["kind"]=="even"]
        self.assertTrue(any(r["leading_rate"]<0 for r in finite))
        self.assertTrue(any(r["leading_rate"]>0 for r in finite))
        self.assertTrue(all(r["residual"]<1.e-11 for r in finite))
        self.assertIn('data-page="papers"',page)
        self.assertIn('id="thirdField"',page)
        self.assertIn('id="authorFit"',page)
        self.assertEqual(len(alignment["trials"]),4)
        self.assertEqual(sum(r["matched"] for r in alignment["trials"]),12)
        for t in alignment["trials"]:
            for run in t["runs"]:
                end=run["trace"][-1]
                self.assertEqual(end["time"],36000)
                self.assertLess(end["relative_l2"],.00026 if t["domain"]["n"]==39 else .00064)
                self.assertLess(end["other_bins_l2"],.007)
                self.assertEqual(len(base64.b64decode(run["target"]["xy_i8"])),2*t["domain"]["n"]**2)
        self.assertEqual(third["trace"][-1]["time"],72000)
        self.assertGreater(third["trace"][-1]["peaks"][2]["share"],.18)
        self.assertLess(third["trace"][-1]["relative_l2"],.0011)
        self.assertEqual(len(base64.b64decode(third["target"]["xy_i8"])),2*39**2)
        self.assertGreater(retinal["versions"]["journal"]["panels"]["34b"]["signed_power"],.99)
        self.assertLess(retinal["versions"]["author"]["panels"]["34b"]["signed_power"],-.99)
        for score in editions["author_fit"]["34b"]["scores"]:
            self.assertEqual(score["passed_metric_count"],6)
            self.assertGreater(score["pixel_dice"],.86)
        for row in editions["trials"]:
            if row["panel"]=="34b":
                self.assertEqual(max(row["axis_controls"],key=row["axis_controls"].get),
                                 "90" if row["version"]=="author" else "45")
        self.assertEqual(len([r for r in exchange["rows"] if r["kind"]=="even" and r["transverse_rate"]>0]),72)
        self.assertEqual(len(oblique["trials"]),4)
        for row in oblique["trials"]:
            self.assertLess(row["stability"]["leading"],0)
            self.assertLess(max(map(abs,row["stability"]["translations"])),1.e-6)
            self.assertLess(row["residuals"][-1],5.e-12)
            self.assertEqual({tuple(w["mode"]) for w in row["peaks"][:2]}, {(3,3),(3,1)})
        self.assertIn('data-page="sensitivity"',page)
        self.assertEqual(period["matched_checkpoints"],20)
        self.assertEqual(len(period["trials"]),12)
        for row in period["trials"]:
            for run in row["runs"]:
                self.assertEqual(len(base64.b64decode(run["field"]["xy_i8"])),2*row["domain"]["n"]**2)
                end=run["trace"][-1]
                if row["period_factor"]==1:
                    self.assertLess(end["relative_l2"],.004)
                if row["period_factor"]==.95:
                    self.assertGreater(end["off_cell_l2"],.7)
        self.assertEqual(len(rates["trials"]),12)
        for row in rates["trials"]:
            self.assertLess(row["leading"],0)
            self.assertLess(row["probe"]["absolute_error"],1.e-7)
        self.assertEqual(len(episodes["totals"]),4)
        for row in episodes["totals"].values():
            self.assertEqual((row["ever"],row["rolls"],row["disagreements"]),(24,96,0))
        self.assertEqual(len(competition["trials"]),4)
        for row in competition["trials"]:
            for run in row["runs"]:
                self.assertEqual(run["trace"][-1]["time"],36000)
                end=run["trace"][-1]
                if row["period_factor"]==.95:
                    target=next(t for t in oblique["trials"] if t["kind"]==row["kind"] and t["domain"]["n"]==39)
                    for step in run["trace"][1:]:
                        self.assertAlmostEqual(step["separation_deg"],40.89339465,places=6)
                    for wave,ref in zip(end["peaks"][:2],target["peaks"][:2]):
                        self.assertLess(abs(wave["share"]-ref["share"]),6.e-7)
                elif row["kind"]=="odd" and run["seed"]==11:
                    self.assertGreater(end["peaks"][2]["share"],.18)
                else:
                    self.assertGreater(sum(w["share"] for w in end["peaks"][:2]),.99)
                for step in run["trace"]:
                    self.assertLessEqual(sum(w["share"] for w in step["peaks"]),1.0000001)
        self.assertIn('data-page="solvers"',page)
        self.assertIn('data-page="transient"',page)
        self.assertEqual(len(bridge["trials"]),26)
        for row in bridge["trials"]+bridge["finite_controls"]:
            self.assertLess(row["relative_l2"],1e-7)
        self.assertEqual(len(squares["trials"]),9)
        for trial in match["trials"]:
            for run in trial["runs"]:
                self.assertLess(run["trace"][-1]["relative_l2"], run["trace"][0]["relative_l2"])
        self.assertIn('id="wideTime"',page)
        self.assertEqual(len(extended["trials"]),len(wide["trials"]))
        for short,long in zip(wide["trials"],extended["trials"]):
            self.assertEqual(short["domain"],long["domain"])
            self.assertEqual(len(short["runs"]),len(long["runs"]))
            for start,end in zip(short["runs"],long["runs"]):
                self.assertEqual(start["seed"],end["seed"])
                self.assertEqual(end["trace"][-1]["time"],12000)
                self.assertAlmostEqual(start["trace"][-1]["rms"],end["trace"][0]["rms"])
                self.assertAlmostEqual(sum(power for _,power in end["radial_q_share"]),1.)
        self.assertIn('data-page="wide"',page)
        self.assertEqual(len(wide["trials"]),5)
        self.assertEqual(len(stability["fields"]),2)
        for t in wide["trials"]:
            for run in t["runs"]:
                self.assertEqual(len(base64.b64decode(run["local_xy_i8"],validate=True)),2*t["domain"]["n"]**2)
                self.assertAlmostEqual(sum(power for _,power in run["radial_q_share"]),1.)
                if t["domain"]["angle"]==90:
                    self.assertTrue(run["reference_match"])
                    self.assertGreater(run["trace"][-1]["ring_share"],.92)
        for f in stability["fields"]:
            for row in f["scan"]:
                self.assertEqual(sum(r["multiplicity"] for r in row["sectors"]),row["cells"]**2-1)
                self.assertEqual(row["leading"],max(r["rate"] for r in row["sectors"]))
                self.assertLess(row["leading"],0.)
            self.assertTrue(all(p["absolute_error"]<1.e-7 for p in f["probes"]))
        self.assertEqual(len(geometry["panels"]),16)
        for row in geometry["panels"]:
            for name in ["independent_mask","generated_mask"]:
                self.assertEqual(len(base64.b64decode(row[name],validate=True)),4608)
        self.assertEqual(sum(r["registered"]["passed_metric_count"]==6 for r in geometry["panels"]),5)
        for row in main["trials"]+late["trials"]:
            for sample in row["runs"]:
                self.assertEqual(len(base64.b64decode(sample["field"]["xy_i8"])),2*row["domain"]["n"]**2)
        for s in STUDIES:
            self.assertFalse(load(s).get("calibration_claim_allowed",False))

    def test_predictions(self):
        x=load("emergence")["trials"]
        self.assertEqual(sum(len(t["runs"]) for t in x),204)
        baseline={}
        for t in x:
            c=t["domain"]
            for run in t["runs"]:
                key=c["kind"],c["angle"],run["seed"]
                if t["test"] in ("primary","below"):
                    self.assertLess(abs(run["early_rate"]-t["excess"]),4.e-7)
                    self.assertEqual(run["dominant"]["parity"],c["kind"])
                    self.assertEqual(run["rms"][-1]>.001,t["test"]=="primary")
                if t["test"]=="primary":
                    baseline[key]=run
        for t in x:
            if t["test"] in ("space","time","orientation","finite","detuned"):
                c=t["domain"]
                for run in t["runs"]:
                    ref=baseline[c["kind"],c["angle"],run["seed"]]
                    self.assertEqual(run["family"],ref["family"])
        self.assertEqual(len(baseline),36)

    def test_stationary_and_transient_claims_separate(self):
        trials=load("late")["trials"]
        self.assertEqual(sum(len(t["runs"]) for t in trials),20)
        for t in trials:
            if t["domain"]["bias"]==0:
                for run in t["runs"]:
                    a,b,c=sorted(run["amplitudes"])
                    self.assertLess(a,.01*c)
                    self.assertGreater(b,.99*c)
        probes=[p for row in load("stencil")["rows"] for p in row["probes"]]
        self.assertEqual(len(probes),12)
        for p in probes:
            self.assertLess(p["absolute_error"],2e-7)
            self.assertEqual(p["fraction"]>1,p["observed"]>0)
