"""Independent fixed-M96 outer-radius audit from stored weighted rows."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

FLOATING_MARGIN = 5e-12
DEFAULT_QUANTUM = 1e-9
EXPECTED_WEAK_RADIUS = 0.009859479091980988
CONSERVATIVE_COMMON_ENDPOINT = 0.0105
EXPECTED_REPORTS = {
    "bressloff-translation-weighted.json": (21, "bressloff-translation-weighted-v1", "5069d3a221f9c696dd0e8aff44f443ab661919e44f5808642462545473b68e97", 25),
    "bressloff-translation-27.json": (27, "bressloff-translation-weighted-27-v1", "18e9a0570178983a73188987cf11fc027ad9ef1d778e24e4710b5ade64fd8c5f", 26),
    "bressloff-translation-33.json": (33, "bressloff-translation-weighted-33-v1", "e1caff7232c6d4d5535e324a8faf25503259f5ec4882de7f13a6ec83aea2f959", 26),
}
CONSTANT_KEYS = ("k", "projected", "linear_norm", "e0", "e1", "w", "tau",
                 "l1", "l2", "l3", "l4", "t3", "e2", "e3", "weighted_e2",
                 "g")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_sha256(path):
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"nonfinite constant: {label}")


def validate_report_data(report, expected_n, expected_format):
    if report.get("format") != expected_format:
        raise ValueError("wrong report format")
    if report.get("model_family") != "bressloff_orientation_hypercolumn" or report.get("source_key") != "bressloff-2001":
        raise ValueError("wrong source metadata")
    if report.get("n") != expected_n or report.get("m") != 96:
        raise ValueError("wrong N,M")
    control = report.get("control")
    evidence = control.get("evidence") if isinstance(control, dict) else None
    if not isinstance(control, dict) or not isinstance(evidence, dict):
        raise ValueError("missing control source")
    if evidence.get("floating_margin") != FLOATING_MARGIN:
        raise ValueError("nondefault arithmetic margin")
    if not control.get("weyl_ordering_satisfied") or control.get("post_analysis_weyl", {}).get("weyl_ordering_satisfied", True) is False:
        raise ValueError("bad Weyl control")
    if evidence.get("dimension") != [expected_n, expected_n, 96]:
        raise ValueError("bad control dimension")
    if not evidence.get("full_complement_lower", 0.0) > 0.0 or evidence.get("bound", {}).get("positive", True) is False:
        raise ValueError("bad complementary-gap source")
    rows = control.get("annulus_rows", []) + control.get("geometric_grid_rows", [])
    expected_count = EXPECTED_REPORTS[next(name for name, item in EXPECTED_REPORTS.items() if item[0] == expected_n)][3]
    if len(rows) != expected_count:
        raise ValueError("invalid prior row count")
    if not rows:
        raise ValueError("no prior rows")
    first = rows[0]
    for key in CONSTANT_KEYS:
        if key not in first:
            raise ValueError(f"missing prior constant: {key}")
        _finite(first[key], key)
        for index, row in enumerate(rows[1:], 1):
            if key not in row or not math.isclose(row[key], first[key], rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(f"uniform constant mismatch: {key} row {index}")
    for index, row in enumerate(rows):
        if row.get("status") != "valid" or row.get("positive") is not True or row.get("positive_complement") is not True:
            raise ValueError(f"nonpositive prior row {index}")
        for key in ("a", "b", "Delta", "trial_loss", "base", "complement_lower", "normalized_lower_coefficient"):
            _finite(row.get(key), f"row {index} {key}")
    weak = float(rows[-1]["b"])
    if not math.isclose(weak, EXPECTED_WEAK_RADIUS, rel_tol=0.0, abs_tol=1e-15) or rows[-1]["b"] <= rows[-1]["a"]:
        raise ValueError("wrong full interval endpoint")
    row_constants = {key: first[key] for key in CONSTANT_KEYS}
    row_constants["weyl_ordering"] = bool(control["weyl_ordering_satisfied"])
    reconstructed = row_coefficients(first["a"], first["b"], **row_constants)
    if reconstructed["positive"] is not True:
        raise ValueError("no initial positive point")
    for index, row in enumerate(rows):
        got = row_coefficients(row["a"], row["b"], **row_constants)
        for key in ("Delta", "trial_loss", "base", "complement_lower", "normalized_lower_coefficient"):
            if not math.isclose(got[key], row[key], rel_tol=1e-12, abs_tol=1e-14):
                raise ValueError(f"row reconstruction mismatch: {key} row {index}")
        if got["positive"] is not row["positive"]:
            raise ValueError(f"row sign reconstruction mismatch: row {index}")
    return weak


def validate_reports(paths, quantum=DEFAULT_QUANTUM):
    if not math.isfinite(quantum) or quantum <= 0.0 or quantum > 1e-6:
        raise ValueError("quantum must be positive and no coarser than 1e-6")
    paths = [Path(path) for path in paths]
    if {path.name for path in paths} != set(EXPECTED_REPORTS) or len(paths) != 3:
        raise ValueError("inputs are not exactly the intended three reports")
    reports = []
    for path in paths:
        expected_n, expected_format, expected_hash, _ = EXPECTED_REPORTS[path.name]
        if normalized_sha256(path) != expected_hash:
            raise ValueError(f"source hash mismatch: {path.name}")
        with path.open(encoding="utf-8") as handle:
            report = json.load(handle)
        weak = validate_report_data(report, expected_n, expected_format)
        reports.append((path, report, weak))
    weak = reports[0][2]
    if any(not math.isclose(item[2], weak, rel_tol=0.0, abs_tol=1e-15) for item in reports):
        raise ValueError("full interval endpoints disagree")
    return reports, weak


def row_coefficients(a, b, *, projected, linear_norm, k, e0, e1, w, tau,
                     l1, l2, l3, l4, t3, e2, e3, weighted_e2, g,
                     weyl_ordering):
    """Re-derive both stored branches without solving or spectral calls."""
    v = math.sqrt(1.0 + (b * w) ** 2)
    delta = tau + b * l1 + b * b * l2 / 2.0 + b ** 3 * l3 / 6.0
    trial_loss = (tau * v * v / a ** 2 + b * t3
                  + b * b * (l2 * w * w / 2.0 + l3 * w / 3.0
                             + l4 * v * v / 24.0)
                  + b ** 3 * l3 * w * w / 6.0)
    base = (min(0.0, projected) - FLOATING_MARGIN) / a ** 2
    base += -linear_norm / a + k - trial_loss
    old_e = (e0 / a + e1 + b * e2
             + b * b * (l2 * w / 2.0 + l3 * v / 6.0) + tau * v / a)
    remainder = (e0 / a + e1 + b * b * e3
                 + b ** 3 * (l3 * w / 6.0 + l4 * v / 24.0)
                 + tau * v / a)
    complement = g - delta
    result = {
        "a": float(a), "b": float(b), "v_b": v, "g": float(g),
        "k": float(k), "projected": float(projected),
        "linear_norm": float(linear_norm), "e0": float(e0), "e1": float(e1),
        "w": float(w), "tau": float(tau), "l1": float(l1), "l2": float(l2),
        "l3": float(l3), "l4": float(l4), "t3": float(t3), "e2": float(e2),
        "e3": float(e3), "weighted_e2": float(weighted_e2),
        "Delta": float(delta), "trial_loss": float(trial_loss),
        "base": float(base), "complement_lower": float(complement),
        "weyl_ordering": bool(weyl_ordering),
        "positive_complement": bool(complement > 0.0),
        "old_E_over_r_upper": float(old_e),
        "weighted_remainder_over_sqrt_g": float(remainder / math.sqrt(g)) if g > 0 else None,
    }
    if not weyl_ordering or g <= 0.0 or complement <= 0.0:
        result.update(status="failed", positive=None,
                      normalized_lower_coefficient=None,
                      old_normalized_lower_coefficient=None,
                      failure_branch="positive_complement" if complement <= 0.0 else "weyl_or_gap")
        result["limit_branch"] = result["failure_branch"]
        return result
    old_penalty = old_e * old_e / complement
    weighted_e = b * weighted_e2 + remainder / math.sqrt(g)
    weighted_penalty = weighted_e * weighted_e / (1.0 - delta / g)
    old_coefficient = base - old_penalty
    coefficient = base - weighted_penalty
    result.update(status="valid", positive=bool(coefficient > 0.0),
                  old_schur_penalty=float(old_penalty),
                  weighted_E_over_r_upper=float(weighted_e),
                  weighted_schur_penalty=float(weighted_penalty),
                  old_normalized_lower_coefficient=float(old_coefficient),
                  normalized_lower_coefficient=float(coefficient),
                  limit_branch="schur_coefficient" if coefficient <= 0.0 else None)
    return result


def _constants(control):
    first = (control["annulus_rows"] + control["geometric_grid_rows"])[0]
    post = control.get("post_analysis_weyl", {})
    return {
        "projected": float(first["projected"]), "linear_norm": float(first["linear_norm"]),
        "k": float(first["k"]), "e0": float(first["e0"]), "e1": float(first["e1"]),
        "w": float(first["w"]), "tau": float(first["tau"]),
        "l1": float(first["l1"]), "l2": float(first["l2"]),
        "l3": float(first["l3"]), "l4": float(first["l4"]),
        "t3": float(first["t3"]), "e2": float(first["e2"]),
        "e3": float(first["e3"]), "weighted_e2": float(first["weighted_e2"]),
        "g": float(first["g"]),
        "weyl_ordering": bool(control["weyl_ordering_satisfied"] and post.get("weyl_ordering_satisfied", True)),
    }


def find_branch_endpoint(a, upper, constants, branch, quantum=DEFAULT_QUANTUM, iterations=80):
    """Find a sufficient-bound branch limit by bisection, then round down."""
    low = float(a)
    high = float(upper)
    def qualifies(radius):
        row = row_coefficients(a, radius, **constants)
        return row["positive_complement"] if branch == "positive_complement" else row["positive"] is True
    if not qualifies(a):
        raise ValueError("no initial positive point")
    if qualifies(high):
        raise ValueError("no true bracket")
    for _ in range(iterations):
        mid = (low + high) / 2.0
        if qualifies(mid):
            low = mid
        else:
            high = mid
    raw = low
    endpoint = math.floor(raw / quantum + 1e-12) * quantum
    while endpoint >= a and not qualifies(endpoint):
        endpoint -= quantum
    return {"raw_endpoint": raw, "endpoint": endpoint, "step": quantum,
            "row": row_coefficients(a, endpoint, **constants),
            "next_row": row_coefficients(a, endpoint + quantum, **constants)}


def find_outer_endpoint(a, upper, constants, quantum=DEFAULT_QUANTUM, iterations=80):
    return find_branch_endpoint(a, upper, constants, "weighted_coefficient", quantum, iterations)


def load_report(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def analyze(reports, quantum=DEFAULT_QUANTUM):
    loaded, weak = validate_reports(reports, quantum)
    widths = []
    for path, report, _ in loaded:
        control = report["control"]
        c = _constants(control)
        prior_rows = control.get("annulus_rows", []) + control.get("geometric_grid_rows", [])
        reconstructed = [row_coefficients(row["a"], row["b"], **c) for row in prior_rows]
        compare_keys = ("Delta", "trial_loss", "base", "complement_lower",
                        "normalized_lower_coefficient", "positive")
        max_diffs = {}
        for key in compare_keys:
            values = []
            for old, new in zip(prior_rows, reconstructed):
                if isinstance(old.get(key), bool):
                    values.append(float(old[key] != new[key]))
                elif old.get(key) is not None and new.get(key) is not None:
                    values.append(abs(float(old[key]) - float(new[key])))
            max_diffs[key] = max(values, default=0.0)
        widths.append({"n": int(report["n"]), "m": int(report["m"]),
                       "source_report": "reports/" + path.name, "constants": c,
                       "prior_row_reconstruction": {"count": len(prior_rows), "max_abs_differences": max_diffs,
                                                     "all_positive_signs_match": max_diffs["positive"] == 0.0},
                       "positive_complement_limit": find_branch_endpoint(weak, max(0.05, weak * 2.0), c, "positive_complement", quantum),
                       "endpoint": find_outer_endpoint(weak, max(0.05, weak * 2.0), c, quantum)})
    common = min(item["endpoint"]["endpoint"] for item in widths)
    for item in widths:
        item["common_endpoint_row"] = row_coefficients(weak, common, **item["constants"])
        item["common_next_row"] = row_coefficients(weak, common + quantum, **item["constants"])
        item["conservative_common_row"] = row_coefficients(weak, CONSERVATIVE_COMMON_ENDPOINT, **item["constants"])
        item["conservative_common_margins"] = {
            "to_weighted_coefficient_raw_limit": item["endpoint"]["raw_endpoint"] - CONSERVATIVE_COMMON_ENDPOINT,
            "to_positive_complement_raw_limit": item["positive_complement_limit"]["raw_endpoint"] - CONSERVATIVE_COMMON_ENDPOINT,
            "weighted_coefficient_at_endpoint": item["conservative_common_row"]["normalized_lower_coefficient"],
            "positive_complement_at_endpoint": item["conservative_common_row"]["complement_lower"],
        }
        if item["common_endpoint_row"]["positive"] is not True:
            raise ValueError("common row fail")
        item.pop("constants")
    return weak, widths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n21", type=Path, required=True)
    parser.add_argument("--n27", type=Path, required=True)
    parser.add_argument("--n33", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quantum", type=float, default=DEFAULT_QUANTUM)
    args = parser.parse_args()
    weak, widths = analyze([args.n21, args.n27, args.n33], args.quantum)
    common = min(item["common_endpoint_row"]["b"] for item in widths)
    output = {
        "format": "bressloff-translation-outer-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "independent fixed-M96 coupled-stability outer-radius audit",
        "public_claim_level": "conditional finite arithmetic bound; no stability claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "n_values": [21, 27, 33], "m": 96, "weak_radius": weak,
        "rounding_quantum": args.quantum,
        "source_checks": [{"path": "reports/" + p.name, "normalized_lf_sha256": normalized_sha256(p)} for p in (args.n21, args.n27, args.n33)],
        "method": "Re-derived row_coefficients from stored constants; fixed a=r_weak; bisection; common rounded-down endpoint; no field solve or eigensolve.",
        "extension_rationale": {
            "implementation_references": [
                "tools/bressloff_translation_weighted.py: analyze computes l1 and l2 from d1 and d2 at zero; row_coefficients applies the Taylor inequality and contains inline l4",
                "tools/bressloff_translation_refinement.py: third_directional_diagonal_bound supplies l3; wider_tail_tau supplies tau",
            ],
            "l1_l2_scope": "Taylor coefficients evaluated at zero; not global bounds",
            "l3_l4_scope": "global derivative bounds",
            "l3_l4_source": "tools/bressloff_translation_refinement.py: third_directional_diagonal_bound for l3; tools/bressloff_translation_weighted.py inline l4",
            "tau_source": "tools/bressloff_translation_refinement.py: wider_tail_tau, using the separate exp(-50) tail cutoff",
            "physical_wave_shift_norm": "Q*sqrt(3/2)",
            "gaussian_difference_scale_factors": {"third_order": "1+27", "fourth_order": "1+81"},
            "scalar_derivative_maxima": "l1 and l2 are the stored zero-point Taylor coefficients from d1 and d2",
            "global_cubic_remainder": "l3 and l4 provide the global derivative bounds used for the remainder and fourth-order loss",
            "tail_cutoff": "separate exp(-50) contribution retained in tau",
            "fixed_discretization": "same lattice, finite projection, kernel-shift cutoffs, and retained indices",
        },
        "applicability_audit": {
            "zero_taylor_coefficients": {"valid_as_basepoint_coefficients": True, "scope": "l1 and l2 are evaluated at zero and are not asserted global"},
            "global_derivative_bounds": {"valid_beyond_weak_radius": True, "scope": "l3 and l4 only; sourced from the global derivative bounds described above"},
            "taylor_remainder_bounds": {"valid_beyond_weak_radius": True, "basis": "zero-point l1/l2 coefficients plus global l3/l4 remainder terms, with stored T3, E2, E3 and fourth-order loss retained"},
            "complementary_gap_inequality": {"valid_beyond_weak_radius": True, "condition": "g is the zero-shift stored gap and g-Delta(b)>0 with unchanged Weyl ordering"},
            "uniform_gap_away_from_zero_assumed": False,
            "cubic_delta": "tau + b*l1 + b^2*l2/2 + b^3*l3/6",
            "fourth_trial_loss": "all l2, l3, l4, w, v_b, tau and T3 terms retained",
            "retained_assumptions": ["global third-derivative bound", "fourth trial loss", "retained tau", "fixed lattice constants", "fixed finite projection and indices", "5e-12 arithmetic margin"],
            "unsupported_extensions": ["No continuum/all-angle stability claim", "No fresh field solve or eigensolve", "Stored reports remain finite sampled source evidence"],
        },
        "widths": widths,
        "common_conservative_endpoint": common,
        "conservative_common_rounded_endpoint": CONSERVATIVE_COMMON_ENDPOINT,
        "failure_interpretation": "A failed row is a failure of the sufficient bound: positive complement loss is separated from Schur-coefficient loss; it is not an instability result.",
        "limits": ["fixed M96 and retained finite projection", "fixed stored kernel-shift cutoffs and constants", "common endpoint rounded down", "no calibration or stability claim"],
        "reproducible_cli": "$env:OPENBLAS_NUM_THREADS=\"1\"; $env:OMP_NUM_THREADS=\"1\"; $env:MKL_NUM_THREADS=\"1\"; python tools/bressloff_translation_outer.py --n21 reports/bressloff-translation-weighted.json --n27 reports/bressloff-translation-27.json --n33 reports/bressloff-translation-33.json --out reports/bressloff-translation-outer.json",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
