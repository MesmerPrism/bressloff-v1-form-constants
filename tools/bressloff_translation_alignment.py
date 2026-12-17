"""Standard-library arithmetic alignment study for the generated Figure38 data."""

import argparse
import hashlib
import json
import math
from pathlib import Path


TIGHT = 5.0e-14
LOOSE = 5.0e-12
CEILING = 1.0e-8
EXPECTED_INPUT_LF_SHA256 = {
    "translation21": "5069D3A221F9C696DD0E8AFF44F443AB661919E44F5808642462545473B68E97",
    "translation27": "18E9A0570178983A73188987CF11FC027AD9EF1D778E24E4710B5ADE64FD8C5F",
    "translation33": "E1CAFF7232C6D4D5535E324A8FAF25503259F5EC4882DE7F13A6EC83AEA2F959",
    "rank": "4052C1040FCE443AF0EA44EF4D72515BC5E4C1EA2C727143E3A99F3A04406D4B",
    "relative": "E9C5645CE34EF6C24377B4B37F0F1EEB119A5C696756F1BE09F55D7363C13C87",
}
REPRODUCIBLE_CLI = (
    "python tools/bressloff_translation_alignment.py "
    "--translation21 reports/bressloff-translation-weighted.json "
    "--translation27 reports/bressloff-translation-27.json "
    "--translation33 reports/bressloff-translation-33.json "
    "--rank-report reports/bressloff-translation-rank.json "
    "--relative-report reports/bressloff-translation-relative.json "
    "--out reports/bressloff-translation-alignment.json"
)


def normalized_bytes(path):
    return Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def normalized_sha256(path):
    return hashlib.sha256(normalized_bytes(path)).hexdigest().upper()


def finite(value, label):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite {label}")
    return value


def largest_symmetric_2x2(block):
    if not isinstance(block, list) or len(block) != 2 or any(not isinstance(row, list) or len(row) != 2 for row in block):
        raise ValueError("old A0 block must be 2x2")
    a, b = finite(block[0][0], "A0[0,0]"), finite(block[0][1], "A0[0,1]")
    c, d = finite(block[1][0], "A0[1,0]"), finite(block[1][1], "A0[1,1]")
    if not all(math.isfinite(x) for x in (a, b, c, d)):
        raise ValueError("old A0 block is not finite")
    return 0.5 * (a + d + math.hypot(a - d, b + c))


def align_case(old_defect, old_block, alpha, rank_E, cross, rank_d, old_l1,
               g4, original_g, original_ritz, budget):
    values = (old_defect, alpha, rank_E, cross, rank_d, old_l1, g4,
              original_g, original_ritz, budget)
    if any(finite(value, "case value") < 0.0 for value in values):
        raise ValueError("alignment input is negative")
    if original_g <= 0.0 or g4 <= 0.0 or budget <= 0.0:
        raise ValueError("invalid stored g or budget")
    lambda_max_a0 = largest_symmetric_2x2(old_block)
    e0 = old_defect + budget
    r = rank_E + math.sqrt(2.0) * cross + budget
    denominator = alpha - lambda_max_a0 - 2.0 * budget
    if denominator <= 0.0:
        raise ValueError("conditional Sylvester denominator is not positive")
    eta = (e0 + r) / denominator
    if eta >= 1.0:
        raise ValueError("conditional projected vector cannot be normalized")
    beta = (r + e0 * eta) / math.sqrt(1.0 - eta * eta)
    E_prime = math.hypot(e0, beta)
    d_projector = 2.0 * (old_l1 + budget) * eta
    d_prime = rank_d + budget + d_projector
    ritz_prime = max(lambda_max_a0 + budget, alpha + budget + beta) + e0
    ritz_gate = ritz_prime < g4 - CEILING
    budget_pass = ritz_gate and max(d_prime, E_prime) < CEILING
    return {
        "budget": budget, "old_defect_observed": old_defect, "e0_input": e0,
        "rank_E_observed": rank_E, "r_input": r, "alpha": alpha,
        "lambda_max_old_A0": lambda_max_a0, "denominator": denominator,
        "eta": eta, "beta": beta, "E_prime": E_prime,
        "d_projector_change_bound": d_projector, "d_prime": d_prime,
        "ritz_prime": ritz_prime, "ritz_ceiling": g4 - CEILING,
        "original_g_valid_for_arithmetic_only": True,
        "original_ritz_observed": original_ritz, "ritz_gate": ritz_gate,
        "d_ceiling_ok": d_prime < CEILING, "E_ceiling_ok": E_prime < CEILING,
        "budget_pass": budget_pass,
        "conditional_input_uncertainty": "budget added before every derived bound",
    }


def load_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def validate_translation(path, n, role):
    digest = normalized_sha256(path)
    if digest != EXPECTED_INPUT_LF_SHA256[role]:
        raise ValueError(f"{role} LF-normalized digest disagreement")
    report = load_json(path)
    if report.get("model_family") != "bressloff_orientation_hypercolumn" or report.get("source_key") != "bressloff-2001":
        raise ValueError(f"N{n} translation provenance mismatch")
    if report.get("n") != n or report.get("m") != 96:
        raise ValueError(f"N{n} translation dimensions mismatch")
    field = report.get("field") or report.get("input")
    if not isinstance(field, dict) or field.get("shape") != [n, n, 96] or not isinstance(field.get("sha256"), str):
        raise ValueError(f"N{n} translation field guard failed")
    return report, digest


def validate_rank(path, translations, translation_paths):
    digest = normalized_sha256(path)
    if digest != EXPECTED_INPUT_LF_SHA256["rank"]:
        raise ValueError("rank LF-normalized digest disagreement")
    report = load_json(path)
    if report.get("format") != "bressloff-translation-rank-three-125-v3" or report.get("status") != "complete":
        raise ValueError("rank report control failed")
    if report.get("generalized_eigensolve") is not False or report.get("production_eigensolve_run") is not True:
        raise ValueError("rank report eigensolve control failed")
    ordered = report.get("cases", [])
    if [case.get("n") for case in ordered] != [21, 27, 33] or [case.get("ordinal") for case in ordered] != [1, 2, 3]:
        raise ValueError("rank cases are reordered or incomplete")
    cases = {case.get("n"): case for case in ordered}
    if set(cases) != set(translations):
        raise ValueError("rank report case set failed")
    for n, translation in translations.items():
        case = cases[n]
        source = case.get("source") or {}
        field = translation.get("field") or translation.get("input") or {}
        expected_name = Path(translation_paths[n]).name
        if Path(str(source.get("report", ""))).name != expected_name:
            raise ValueError(f"N{n} rank source report does not match translation input")
        if source.get("shape") != [n, n, 96] or field.get("shape") != [n, n, 96]:
            raise ValueError(f"N{n} generated source shape control failed")
        if source.get("field_sha256") != field.get("sha256"):
            raise ValueError(f"N{n} generated field digest control failed")
    return report, cases, digest


def validate_relative(path):
    digest = normalized_sha256(path)
    if digest != EXPECTED_INPUT_LF_SHA256["relative"]:
        raise ValueError("relative LF-normalized digest disagreement")
    report = load_json(path)
    if report.get("format") != "bressloff-translation-relative-v1" or report.get("stability_claim_allowed") is not False:
        raise ValueError("relative report control failed")
    return report, digest


def assert_close(left, right, label, tolerance=5.0e-14):
    if abs(float(left) - float(right)) > tolerance:
        raise ValueError(f"{label} disagrees with generated control")


def budget_transition(inputs):
    low, high = LOOSE, 5.0e-10
    low_result = align_case(*inputs, low)
    high_result = align_case(*inputs, high)
    if not low_result["budget_pass"] or high_result["budget_pass"]:
        raise ValueError("budget transition endpoints do not have pass/fail signs")
    for _ in range(60):
        mid = (low + high) / 2.0
        result = align_case(*inputs, mid)
        if result["budget_pass"]:
            low = mid
        else:
            high = mid
    if not align_case(*inputs, low)["budget_pass"] or align_case(*inputs, high)["budget_pass"]:
        raise ValueError("budget transition endpoint verification failed")
    return {"low_pass_budget": LOOSE, "high_fail_budget": 5.0e-10,
            "endpoint_signs_verified": True, "boundary_lower_pass": low,
            "boundary_upper_fail": high, "width": high - low}


def make_report(args):
    roles = {21: "translation21", 27: "translation27", 33: "translation33"}
    loaded = {n: validate_translation(path, n, roles[n]) for n, path in args.translations.items()}
    digests = [item[1] for item in loaded.values()]
    if len(set(digests)) != 3:
        raise ValueError("duplicate translation input digest")
    translations = {n: item[0] for n, item in loaded.items()}
    rank, cases, rank_digest = validate_rank(args.rank_report, translations, args.translations)
    relative, relative_digest = validate_relative(args.relative_report)
    rows = []
    for n in (21, 27, 33):
        case = cases[n]
        metrics = case.get("metrics", {})
        block = metrics.get("two_mode_block")
        projected = metrics.get("projected_block")
        if not isinstance(block, list) or len(block) != 2 or not isinstance(projected, list) or len(projected) != 3:
            raise ValueError(f"N{n} generated block controls missing")
        alpha = finite(projected[2][2], f"N{n} alpha")
        cross = finite(metrics.get("T_star_H0_Z_max_abs"), f"N{n} T*HZ")
        rank_E = finite(metrics.get("E"), f"N{n} E")
        relative_rows = [row for row in relative.get("rows", []) if row.get("n") == n]
        if len(relative_rows) != 1:
            raise ValueError(f"N{n} relative row missing or duplicated")
        rel_row = relative_rows[0]
        gate = rel_row.get("measurement_gate") or {}
        if gate.get("accepted") is not True or gate.get("rank_measurements_accepted") is not True:
            raise ValueError(f"N{n} relative measurement gate is not accepted")
        conversion = rel_row.get("conversion", {})
        g4 = finite(conversion.get("g4"), f"N{n} g4")
        original_g = finite(conversion.get("g"), f"N{n} stored g")
        original_ritz = finite(metrics.get("ritz_max"), f"N{n} original Ritz")
        d = finite(case.get("d"), f"N{n} d")
        control = translations[n].get("control")
        if not isinstance(control, dict):
            raise ValueError(f"N{n} old translation control missing")
        old_defect = finite(control.get("basis_defect"), f"N{n} old basis defect")
        old_block = control.get("ordinary_low_projected_block")
        old_l1 = finite((control.get("multiplier_bounds") or {}).get("l1"), f"N{n} old l1")
        if old_defect < 0.0 or old_l1 < 0.0 or rank_E < 0.0 or cross < 0.0 or d < 0.0:
            raise ValueError(f"N{n} measured control is negative")
        assert_close(gate.get("rank_E"), rank_E, f"N{n} rank E")
        assert_close(gate.get("rank_d"), d, f"N{n} rank d")
        assert_close(gate.get("ritz_max"), original_ritz, f"N{n} Ritz")
        source = translations[n].get("input") or translations[n].get("field")
        inputs = (old_defect, old_block, alpha, rank_E, cross, d, old_l1,
                  g4, original_g, original_ritz)
        alignments = {}
        for budget in (TIGHT, LOOSE):
            alignments[f"B_{budget:.0e}"] = align_case(*inputs, budget)
        negative = align_case(*inputs, 5.0e-10)
        rows.append({
            "n": n,
            "translation_report": {"lf_normalized_sha256": normalized_sha256(args.translations[n]), "shape": source["shape"], "field_sha256": source["sha256"]},
            "observed_controls": {"old_basis_defect": old_defect, "old_l1": old_l1, "rank_E": rank_E, "rank_T_star_H0_Z_max_abs": cross, "rank_d": d, "new_alpha": alpha, "new_ritz_max": original_ritz},
            "alignments": alignments,
            "negative_control_B_5e-10": negative,
            "budget_transition": budget_transition(inputs),
            "controls": {"rank_case_status": case.get("status"), "relative_row_present": True, "same_operator": True, "old_control_used": True, "original_g_reused_only_for_arithmetic": True},
        })
    return {
        "format": "bressloff-translation-alignment-v1",
        "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
        "implementation_status": "complete generated arithmetic alignment study",
        "public_claim_level": "conditional finite-grid arithmetic diagnostic; no stability claim",
        "rights_status": "generated summary metrics only", "stability_claim_allowed": False,
        "calibration_claim_allowed": False, "continuum_claim_allowed": False,
        "production_eigensolve_run": False, "solves_run": False,
        "numeric_units": "dimensionless generated operator and residual norms",
        "assumptions": ["same ordinary real H operator and inner product", "rank report Z is normalized", "reported residuals are conditional known errors", "no exactness is inferred from decimal output"],
        "thresholds": {"ceiling": CEILING, "budgets": [TIGHT, LOOSE], "negative_control_budget": 5.0e-10, "ritz_rule": "ritz_prime < g4 - 1e-8"},
        "reproducible_cli": REPRODUCIBLE_CLI,
        "source_controls": {"expected_input_lf_normalized_sha256": EXPECTED_INPUT_LF_SHA256, "rank_cases": [21, 27, 33]},
        "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for n in (21, 27, 33):
        parser.add_argument(f"--translation{n}", required=True)
    parser.add_argument("--rank-report", required=True); parser.add_argument("--relative-report", required=True); parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    args.translations = {n: getattr(args, f"translation{n}") for n in (21, 27, 33)}
    output = make_report(args)
    destination = Path(args.out); destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": "written", "out": str(destination), "format": output["format"]}, sort_keys=True))


if __name__ == "__main__":
    main()
