"""Measurement-backed relative-form assessment using generated JSON reports only."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

MARGIN = 5.0e-12
INERTIA_MARGIN = 1.0e-10
DEFAULT_MOMENT_SCALE = 0.71
INPUT_SHA256 = {
    "bressloff-schur-refinement.json": "872dc39255deb81859ab351994d2a0c24fedbcf16873b6ec0657bd1a2b09c42d",
    "bressloff-schur-27.json": "c9f577352f12958bd8daa5ec624545940af6eb72fed4bf627cf32b70f027bda1",
    "bressloff-schur-33.json": "85876c1ccc15e4a23c1f2a69f28ebbe7a8509ba4eb275ce59c43fd40ad5858c7",
    "bressloff-translation-weighted.json": "5069d3a221f9c696dd0e8aff44f443ab661919e44f5808642462545473b68e97",
    "bressloff-translation-27.json": "18e9a0570178983a73188987cf11fc027ad9ef1d778e24e4710b5ade64fd8c5f",
    "bressloff-translation-33.json": "e1caff7232c6d4d5535e324a8faf25503259f5ec4882de7f13a6ec83aea2f959",
    "bressloff-translation-moment.json": "9175d2c7519198e7e9da44b89f241d64bf17867c6c5aeb338dd0dd8fe9baf4d5",
    "bressloff-translation-rank.json": "4052c1040fce443af0ea44ef4d72515bc5e4c1ea2c727143e3a99f3a04406d4b"
}
EXPECTED = {
    21: ("bressloff-translation-weighted-v1", "bressloff-schur-spectrum-v1", 882),
    27: ("bressloff-translation-weighted-27-v1", "bressloff-schur-27-v1", 1458),
    33: ("bressloff-translation-weighted-33-v1", "bressloff-schur-33-v1", 2178),
}


def normalized_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def normalized_sha256(path: Path) -> str:
    return hashlib.sha256(normalized_bytes(path)).hexdigest()


def verify_input(path: Path) -> None:
    if not path.is_file() or INPUT_SHA256.get(path.name) != normalized_sha256(path):
        raise ValueError(f"source digest mismatch for {path.name}")


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"nonfinite {label}")
    return float(value)


def json_report(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"missing or empty report: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def ordinary_spectrum(schur: dict, n: int) -> list[float]:
    if schur.get("format") != EXPECTED[n][1]:
        raise ValueError(f"unexpected Schur report format for N{n}")
    if n == 21:
        zero = schur.get("sectors", {}).get("zero", {})
        if zero.get("shift") != [0.0, 0.0] or zero.get("n") != 21 or zero.get("m") != 96:
            raise ValueError("N21 Schur report is not the ordinary zero-shift sector")
        values = zero.get("eigenvalues", [])
    else:
        row = schur.get("row", {})
        if row.get("n") != n or row.get("m") != 96 or row.get("ordinary_schur_excluded_modes") != 2:
            raise ValueError(f"N{n} Schur dimensions or mode exclusion are invalid")
        values = row.get("schur_eigenvalues", [])
    if len(values) != EXPECTED[n][2]:
        raise ValueError(f"N{n} ordinary Schur spectrum is incomplete")
    values = [finite(value, f"N{n} spectrum") for value in values]
    if any(left > right for left, right in zip(values, values[1:])):
        raise ValueError(f"N{n} ordinary Schur spectrum is not ordered")
    return values


def exact_conversion(n: int, translation: dict, schur: dict, spectrum: list[float]):
    """Reproduce the existing index-2 full-operator conversion and index 3."""
    control = translation.get("control", {})
    rows = control.get("annulus_rows", [])
    if not rows:
        raise ValueError(f"N{n} translation report has no stored rows")
    row = rows[0]
    if n == 21:
        zero = schur["sectors"]["zero"]
        action_error = finite(zero.get("estimated_error"), f"N{n} action error")
        high = finite(zero["complementary_block"]["coercivity"], f"N{n} high block")
        sigma = finite(control["evidence"]["lift_norm_upper"], f"N{n} lift")
    else:
        source = schur["row"]
        action_error = finite(source["error_budget"]["combined"], f"N{n} action error")
        high = finite(source["high_coercivity_bound"]["coercivity"], f"N{n} high block")
        sigma = finite(source["high_reconstruction"]["coupling_sigma_upper"], f"N{n} lift")
    def convert(index):
        residual = spectrum[index] - action_error - INERTIA_MARGIN
        return min(residual, high) / (1.0 + sigma) ** 2 - MARGIN
    g3_exact = convert(2)
    g4 = convert(3)
    g_stored = finite(row["g"], f"N{n} stored g")
    e0 = finite(row["e0"], f"N{n} two-mode residual")
    if e0 < 0 or not math.isclose(g3_exact - e0, g_stored, rel_tol=0.0, abs_tol=1.0e-16):
        raise ValueError(f"N{n} stored complement gap must equal g3 minus e0")
    return {"g3_exact": g3_exact, "g": g_stored, "g4": g4,
            "action_error": action_error, "inertia_margin": INERTIA_MARGIN,
            "high_block": high, "lift_sigma": sigma,
            "lambda3": spectrum[2], "lambda4": spectrum[3]}


def validate_provenance(n: int, translation: dict, schur: dict):
    if translation.get("model_family") != "bressloff_orientation_hypercolumn":
        raise ValueError(f"N{n} translation model family mismatch")
    if translation.get("source_key") != "bressloff-2001":
        raise ValueError(f"N{n} translation source mismatch")
    if translation.get("n") != n or translation.get("m") != 96:
        raise ValueError(f"N{n} translation dimensions mismatch")
    field = translation.get("field") or translation.get("input")
    source = schur.get("source") or schur.get("field")
    if not isinstance(field, dict) or not isinstance(source, dict):
        raise ValueError(f"N{n} source hash metadata missing")
    if field.get("shape") != [n, n, 96] or source.get("shape") != [n, n, 96]:
        raise ValueError(f"N{n} source shape metadata mismatch")
    if field.get("sha256") != source.get("sha256"):
        raise ValueError(f"N{n} translation/Schur source hashes disagree")


def load_inputs(paths: dict[int, tuple[Path, Path]]):
    result = []
    for n, (translation_path, schur_path) in paths.items():
        verify_input(translation_path)
        verify_input(schur_path)
        translation = json_report(translation_path)
        schur = json_report(schur_path)
        validate_provenance(n, translation, schur)
        spectrum = ordinary_spectrum(schur, n)
        conversion = exact_conversion(n, translation, schur, spectrum)
        constants = translation["control"]["annulus_rows"][0]
        for key in ("k", "projected", "linear_norm", "e0", "e1", "w", "tau",
                    "l1", "l2", "l3", "l4", "t3", "e2", "e3", "weighted_e2"):
            finite(constants.get(key), f"N{n} {key}")
        result.append((n, translation_path, schur_path, constants, conversion,
                       {"translation_size": len(normalized_bytes(translation_path)),
                        "schur_size": len(normalized_bytes(schur_path)),
                        "translation_normalized_sha256": normalized_sha256(translation_path).upper(),
                        "schur_normalized_sha256": normalized_sha256(schur_path).upper()}))
    return result


def coefficient(constants, conversion, a, b, d, error, moment_scale):
    g = conversion["g"]  # Stored g already includes the current e0/Weyl step.
    g4 = conversion["g4"]
    if not (0.0 < a <= b and error >= 0.0 and d >= 0.0 and
            g4 - 2.0 * error >= g - error > 0.0):
        raise ValueError("invalid radius or rank-three gap inputs")
    l3 = constants["l3"] * moment_scale
    l4 = constants["l4"] * moment_scale
    direct = constants["l1"] / math.sqrt((g - error) * (g4 - 2.0 * error))
    # a,b are radii, not the amplitudes |Z*v| and ||y||. Use the worse
    # amplitude case uniformly at every radius pair.
    relative_first = direct + d / (g - error)
    rho = (b * relative_first
           + (constants["tau"] + b * b * constants["l2"] / 2.0
              + b ** 3 * l3 / 6.0) / g)
    v = math.sqrt(1.0 + (b * constants["w"]) ** 2)
    trial = (constants["tau"] * v * v / a ** 2 + b * constants["t3"]
             + b * b * (constants["l2"] * constants["w"] ** 2 / 2.0
                        + l3 * constants["w"] / 3.0 + l4 * v * v / 24.0)
             + b ** 3 * l3 * constants["w"] ** 2 / 6.0)
    base = ((min(0.0, constants["projected"]) - MARGIN) / a ** 2
            - constants["linear_norm"] / a + constants["k"] - trial)
    remainder = (constants["e0"] / a + constants["e1"] + b * b * constants["e3"]
                 + b ** 3 * (l3 * constants["w"] / 6.0 + l4 * v / 24.0)
                 + constants["tau"] * v / a)
    weighted_e = b * constants["weighted_e2"] + remainder / math.sqrt(g)
    penalty = None if rho >= 1.0 else weighted_e * weighted_e / (1.0 - rho)
    return {"a": a, "b": b, "moment_scale": moment_scale,
            "direct_relative_coefficient": direct, "relative_first": relative_first,
            "rho": rho, "trial_loss": trial, "base": base,
            "weighted_E": weighted_e, "weighted_penalty": penalty,
            "coefficient": None if penalty is None else base - penalty,
            "denominators_positive": rho < 1.0}


def measurement_gate(conversion, error, ritz_max, orthogonality_error, rank_three_residual,
                     orthogonality_tolerance, residual_tolerance):
    supplied = all(value is not None for value in
                   (ritz_max, orthogonality_error, rank_three_residual))
    if not supplied:
        return {"status": "pending_rank_three_measurements", "accepted": False}
    values = (ritz_max, orthogonality_error, rank_three_residual)
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        return {"status": "invalid_rank_three_measurements", "accepted": False}
    accepted = (error <= 1.0e-8 and ritz_max < conversion["g4"] - error and
                orthogonality_error <= orthogonality_tolerance and
                rank_three_residual <= residual_tolerance)
    return {"status": "accepted" if accepted else "rejected_rank_three_measurements",
            "accepted": accepted, "ritz_max": ritz_max,
            "orthogonality_error": orthogonality_error,
            "rank_three_residual": rank_three_residual,
            "orthogonality_tolerance": orthogonality_tolerance,
            "residual_tolerance": residual_tolerance}


def validate_moment_report(path: Path):
    report = json_report(path)
    verify_input(path)
    if report.get("format") != "bressloff-translation-moment-v1":
        raise ValueError("unexpected moment report format")
    if report.get("model_family") != "bressloff_orientation_hypercolumn":
        raise ValueError("moment report model family mismatch")
    if report.get("source_key") != "bressloff-2001":
        raise ValueError("moment report source mismatch")
    normalization = report.get("normalization")
    if not isinstance(normalization, dict):
        raise ValueError("moment normalization metadata missing")
    if finite(normalization.get("conservative_bound"), "moment bound") != DEFAULT_MOMENT_SCALE:
        raise ValueError("moment report bound is not the fixed 0.71 sensitivity")
    if report.get("affected_terms") != ["l3", "l4"]:
        raise ValueError("moment report affected terms mismatch")
    if not {"l1", "l2", "tau"}.issubset(report.get("unchanged_terms", [])):
        raise ValueError("moment report does not preserve l1/l2/tau")
    return {"status": "verified_lf_normalized", "normalized_sha256": normalized_sha256(path).upper(),
            "size": len(normalized_bytes(path)),
            "scale": DEFAULT_MOMENT_SCALE}


def validate_rank_report(path: Path, translation_paths):
    verify_input(path)
    report = json_report(path)
    if report.get("format") != "bressloff-translation-rank-three-125-v3":
        raise ValueError("unexpected rank report format")
    if report.get("model_family") != "bressloff_orientation_hypercolumn" or report.get("source_key") != "bressloff-2001":
        raise ValueError("rank report provenance mismatch")
    if report.get("production_eigensolve_run") is not True or report.get("generalized_eigensolve") is not False:
        raise ValueError("rank report eigensolve flags are invalid")
    if report.get("status") != "complete" or len(report.get("cases", [])) != 3:
        raise ValueError("rank report is not a complete three-case report")
    cases = {}
    expected_names = {21: translation_paths[21].name, 27: translation_paths[27].name,
                      33: translation_paths[33].name}
    for ordinal, case in enumerate(report["cases"], 1):
        n = case.get("n")
        if n != (21, 27, 33)[ordinal-1] or n not in expected_names or case.get("m") != 96 or case.get("status") != "complete" or case.get("ordinal") != ordinal:
            raise ValueError("rank cases are not complete, ordered N21/N27/N33 cases")
        source = case.get("source", {})
        if Path(str(source.get("report", ""))).name != expected_names[n]:
            raise ValueError(f"N{n} rank source report mismatch")
        if list(source.get("shape", [])) != [n, n, 96] or not isinstance(source.get("field"), str):
            raise ValueError(f"N{n} rank field identity is invalid")
        actual = translation_paths[n]
        lf = normalized_bytes(actual)
        accepted_hashes = {hashlib.sha256(b).hexdigest().upper()
                           for b in (lf, lf.replace(b"\n", b"\r\n"))}
        if str(source.get("report_sha256", "")).upper() not in accepted_hashes:
            raise ValueError(f"N{n} rank source report hash mismatch")
        ritz = case.get("ritz_values_first_four")
        metrics = case.get("metrics", {})
        derivative = case.get("aperture_derivative_check", {})
        for value, label in ((ritz, f"N{n} Ritz"), (case.get("d"), f"N{n} d"),
                             (metrics.get("E"), f"N{n} E"), (metrics.get("ritz_max"), f"N{n} Ritz max"),
                             (metrics.get("V_orthonormality_error"), f"N{n} V orthogonality"),
                             (metrics.get("T_Z_cross_residual"), f"N{n} T-Z orthogonality"),
                             (derivative.get("relative_error"), f"N{n} derivative error"),
                             (derivative.get("analytic_norm"), f"N{n} derivative norm")):
            if isinstance(value, list):
                if len(value) != 4:
                    raise ValueError(f"malformed {label}")
                [finite(item, label) for item in value]
            else:
                finite(value, label)
        if not (len(ritz) == 4 and ritz == sorted(ritz) and case["d"] <= 1e-8 and
                metrics["E"] <= 1e-8 and derivative["relative_error"] <= 2e-9 and
                derivative["analytic_norm"] > 0.0):
            raise ValueError(f"N{n} rank measurement control failed")
        projected = case.get("projected_derivative_ZZ")
        if not isinstance(projected, list) or len(projected) != 2:
            raise ValueError(f"N{n} derivative components are invalid")
        [finite(x, f"N{n} derivative component") for x in projected]
        if abs(case["d"] - math.hypot(projected[0], projected[1])) > 5.0e-14:
            raise ValueError(f"N{n} d is inconsistent with projected derivative norm")
        if finite(metrics.get("adjoint_residual", case.get("adjoint_residual")), f"N{n} adjoint residual") < 0.0:
            raise ValueError(f"N{n} adjoint residual is invalid")
        if finite(case.get("metrics", {}).get("t_residual", case.get("t_residual", metrics.get("E"))), f"N{n} T residual") < 0.0:
            raise ValueError(f"N{n} T residual is invalid")
        control = case.get("source_report_control", {})
        if not isinstance(control.get("two_mode_block"), list) or len(control["two_mode_block"]) != 2 or finite(control.get("basis_defect"), f"N{n} basis defect") > 5.0e-14:
            raise ValueError(f"N{n} stored two-mode compatibility failed")
        recorded_ritz = [float(token) for token in re.findall(r"[-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?", str(control.get("ritz", "")))]
        if len(recorded_ritz) != 4 or any(abs(left - right) > 5.0e-14 for left, right in zip(ritz, recorded_ritz)):
            raise ValueError(f"N{n} Ritz values disagree with translation source")
        cases[n] = {"field_sha256": source.get("field_sha256"), "ritz_max": metrics["ritz_max"],
                    "orthogonality_error": max(metrics["V_orthonormality_error"], metrics["T_Z_cross_residual"]),
                    "residual": metrics["E"], "d_measured": case["d"],
                    "E_measured": metrics["E"], "derivative_relative_error": derivative["relative_error"]}
    return {"status": "validated_complete", "normalized_sha256": normalized_sha256(path).upper(),
            "size": len(normalized_bytes(path)), "cases": cases}


def build(args):
    paths = {21: (Path(args.n21), Path(args.schur21)),
             27: (Path(args.n27), Path(args.schur27)),
             33: (Path(args.n33), Path(args.schur33))}
    loaded = load_inputs(paths)
    rank = validate_rank_report(Path(args.rank_report), {n: pair[0] for n, pair in paths.items()})
    moment = validate_moment_report(Path(args.moment_report))
    output = {"format": "bressloff-translation-relative-v1",
              "model_family": args.model_family, "source_key": args.source_key,
              "implementation_status": "complete measurement-backed conditional finite-grid assessment",
              "public_claim_level": "conditional arithmetic diagnostic; no stability claim",
              "rights_status": "generated report metadata only", "production_report": True,
              "stability_claim_allowed": False, "calibration_claim_allowed": False,
              "continuum_claim_allowed": False,
              "radius": args.radius, "anchor_a": args.anchor_a, "d": args.d, "E": args.error,
              "moment_scale": args.moment_scale, "floating_margin": MARGIN,
              "moment_verification": moment, "rank_verification": rank,
              "reproducible_cli": args.reproducible_cli,
              "metadata_flags": {"model_family": args.model_family, "source_key": args.source_key,
                                 "implementation_status": "complete measurement-backed assessment",
                                 "public_claim_level": "conditional diagnostic",
                                 "rights_status": "generated report metadata only"},
              "rows": []}
    for n, translation_path, schur_path, constants, conversion, files in loaded:
        measured = rank["cases"][n]
        gate = measurement_gate(conversion, args.error, measured["ritz_max"], measured["orthogonality_error"],
                                measured["residual"], args.orthogonality_tolerance,
                                args.residual_tolerance)
        gate["rank_d"] = measured["d_measured"]
        gate["rank_E"] = measured["E_measured"]
        gate["derivative_relative_error"] = measured["derivative_relative_error"]
        gate["rank_measurements_accepted"] = gate["accepted"] and measured["d_measured"] <= args.d and measured["E_measured"] <= args.error
        if not gate["rank_measurements_accepted"]:
            raise ValueError(f"N{n} rejected measurement gate")
        output["rows"].append({"n": n, "files": files, "conversion": conversion,
                               "measurement_gate": gate,
                               "relative_only": coefficient(constants, conversion, args.anchor_a,
                                                           args.radius, args.d, args.error, 1.0),
                               "relative_plus_moment": coefficient(constants, conversion, args.anchor_a,
                                                                     args.radius, args.d, args.error,
                                                                     args.moment_scale)})
    output["radius_diagnostics"] = radius_diagnostics(loaded, args)
    return output


def radius_diagnostics(loaded, args):
    values = [0.0105, 0.015, 0.016]
    rows = []
    for radius in values:
        cases = []
        for n, _, _, constants, conversion, _ in loaded:
            ordinary = coefficient(constants, conversion, args.anchor_a, radius, args.d, args.error, 1.0)
            moment = coefficient(constants, conversion, args.anchor_a, radius, args.d, args.error, args.moment_scale)
            cases.append({"n": n, "relative_only": ordinary, "relative_plus_moment": moment})
        rows.append({"radius": radius, "cases": cases,
                     "common_relative_sufficient": all(item["relative_only"]["coefficient"] is not None and item["relative_only"]["coefficient"] >= 0.0 for item in cases),
                     "common_moment_sufficient": all(item["relative_plus_moment"]["coefficient"] is not None and item["relative_plus_moment"]["coefficient"] >= 0.0 for item in cases)})
    def common_ok(radius, scale):
        return all((value := coefficient(c, conv, args.anchor_a, radius, args.d, args.error, scale))["coefficient"] is not None and value["coefficient"] > 0.0 for _, _, _, c, conv, _ in loaded)
    def bracket(scale):
        lo, hi = 0.0105, 0.020
        if not common_ok(lo, scale) or common_ok(hi, scale):
            raise ValueError("sufficiency bracket does not have strict pass/fail endpoints")
        for _ in range(40):
            mid = (lo + hi) / 2.0
            if common_ok(mid, scale):
                lo = mid
            else:
                hi = mid
        floor = math.floor(lo * 1.0e9) / 1.0e9
        if not common_ok(floor, scale) or common_ok(floor + 1.0e-9, scale):
            raise ValueError("1e-9 endpoint floor verification failed")
        return {"floor_radius": floor, "lo": lo, "hi": hi,
                "width": hi - lo, "next_quantum_fails": True}
    if not rows[0]["common_relative_sufficient"] or not rows[0]["common_moment_sufficient"]:
        raise ValueError("inner radius is not a connected sufficient starting point")
    return {"fixed_radii": rows, "connected_interval_start": 0.0105,
            "relative_only": bracket(1.0), "relative_plus_moment": bracket(args.moment_scale)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n21", required=True, help="generated weighted N21 report")
    parser.add_argument("--n27", required=True, help="generated weighted N27 report")
    parser.add_argument("--n33", required=True, help="generated weighted N33 report")
    parser.add_argument("--schur21", required=True, help="generated ordinary N21 Schur report")
    parser.add_argument("--schur27", required=True, help="generated ordinary N27 Schur report")
    parser.add_argument("--schur33", required=True, help="generated ordinary N33 Schur report")
    parser.add_argument("--moment-report", required=True, help="verified generated moment report")
    parser.add_argument("--rank-report", required=True, help="complete generated rank-three report")
    parser.add_argument("--out", required=True, help="relative report output path")
    args = parser.parse_args(argv)
    args.anchor_a, args.radius, args.d, args.error = 0.0105, 0.015, 1.0e-8, 1.0e-8
    args.moment_scale = DEFAULT_MOMENT_SCALE
    args.orthogonality_tolerance = args.residual_tolerance = 1.0e-10
    args.model_family, args.source_key = "bressloff_orientation_hypercolumn", "bressloff-2001"
    args.reproducible_cli = "python tools/bressloff_translation_relative.py --n21 reports/bressloff-translation-weighted.json --n27 reports/bressloff-translation-27.json --n33 reports/bressloff-translation-33.json --schur21 reports/bressloff-schur-refinement.json --schur27 reports/bressloff-schur-27.json --schur33 reports/bressloff-schur-33.json --rank-report reports/bressloff-translation-rank.json --moment-report reports/bressloff-translation-moment.json --out reports/bressloff-translation-relative.json"
    result = build(args)
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "out": str(destination),
                      "format": result["format"],
                      "relative_floor": result["radius_diagnostics"]["relative_only"]["floor_radius"],
                      "moment_floor": result["radius_diagnostics"]["relative_plus_moment"]["floor_radius"]}, sort_keys=True))


if __name__ == "__main__":
    main()
