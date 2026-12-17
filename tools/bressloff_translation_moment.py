"""Moment-1.25 aperture-average improvement for the weighted Schur bound.

This module reads only the three stored public-safe translation reports.  It
does not load fields, perform solves, or call eigensolvers.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

FLOATING_MARGIN = 5e-12
SCALE = 0.71
WEAK_RADIUS = 0.009859479091980988
CONSERVATIVE_ENDPOINT = 0.0105
QUANTUM = 1e-9
ALPHA = 2.0 * math.pi / 3.0
TAYLOR_DEGREE = 20
TAYLOR_REMAINDER = ALPHA ** (TAYLOR_DEGREE + 1) / math.factorial(TAYLOR_DEGREE + 1)
INTEGRAL_MEAN_BOUND = 0.5 + math.sin(ALPHA) / (2.0 * ALPHA)
EXACT_GAUSS_BOUND = INTEGRAL_MEAN_BOUND + TAYLOR_REMAINDER
FLOATING_ALLOWANCE = 1e-12
FINITE_GAUSS_BOUND = EXACT_GAUSS_BOUND + FLOATING_ALLOWANCE
CONSERVATIVE_GAUSS_BOUND = 0.71
PRODUCTION_SCHEDULE = {21: 188, 27: 242, 33: 297}
EXPECTED = {
    "bressloff-translation-weighted.json": (21, 188, "bressloff-translation-weighted-v1", "5069d3a221f9c696dd0e8aff44f443ab661919e44f5808642462545473b68e97", 25),
    "bressloff-translation-27.json": (27, 242, "bressloff-translation-weighted-27-v1", "18e9a0570178983a73188987cf11fc027ad9ef1d778e24e4710b5ade64fd8c5f", 26),
    "bressloff-translation-33.json": (33, 297, "bressloff-translation-weighted-33-v1", "e1caff7232c6d4d5535e324a8faf25503259f5ec4882de7f13a6ec83aea2f959", 26),
}
CONSTANT_KEYS = ("k", "projected", "linear_norm", "e0", "e1", "w", "tau", "l1", "l2", "l3", "l4", "t3", "e2", "e3", "weighted_e2", "g")


def normalized_sha256(path):
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _finite(x, label):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"nonfinite value: {label}")


def _rows(report):
    return report["control"].get("annulus_rows", []) + report["control"].get("geometric_grid_rows", [])


def validate_reports(paths):
    paths = [Path(p) for p in paths]
    if {p.name for p in paths} != set(EXPECTED) or len(paths) != 3:
        raise ValueError("inputs must be exactly the three stored translation reports")
    loaded = []
    weak = None
    for path in paths:
        n, aperture, fmt, digest, count = EXPECTED[path.name]
        if normalized_sha256(path) != digest:
            raise ValueError(f"source hash mismatch: {path.name}")
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("format") != fmt or report.get("model_family") != "bressloff_orientation_hypercolumn" or report.get("source_key") != "bressloff-2001":
            raise ValueError(f"source metadata mismatch: {path.name}")
        control = report.get("control", {})
        evidence = control.get("evidence", {})
        if report.get("n") != n or report.get("m") != 96 or evidence.get("aperture_order", aperture) != aperture or PRODUCTION_SCHEDULE[n] != aperture:
            raise ValueError(f"dimension or aperture mismatch: {path.name}")
        if evidence.get("floating_margin") != FLOATING_MARGIN or len(_rows(report)) != count:
            raise ValueError(f"control metadata mismatch: {path.name}")
        if not control.get("weyl_ordering_satisfied") or control.get("post_analysis_weyl", {}).get("weyl_ordering_satisfied", True) is False:
            raise ValueError(f"Weyl ordering is not certified: {path.name}")
        rows = _rows(report)
        if not rows or not all(row.get("status") == "valid" and row.get("positive") is True and row.get("positive_complement") is True for row in rows):
            raise ValueError(f"stored row sign/control mismatch: {path.name}")
        first = rows[0]
        for key in CONSTANT_KEYS:
            if key not in first:
                raise ValueError(f"missing constant {key}: {path.name}")
            _finite(first[key], key)
            if any(not math.isclose(row.get(key), first[key], rel_tol=0.0, abs_tol=1e-15) for row in rows):
                raise ValueError(f"nonuniform constant {key}: {path.name}")
        current_weak = float(rows[-1]["b"])
        if weak is None:
            weak = current_weak
        elif not math.isclose(current_weak, weak, rel_tol=0.0, abs_tol=1e-15):
            raise ValueError("weak radius mismatch")
        loaded.append((path, report, aperture, rows))
    return loaded, weak


def row_coefficients(a, b, constants, l3_scale=SCALE, l4_scale=SCALE):
    c = dict(constants)
    c["l3"] *= l3_scale
    c["l4"] *= l4_scale
    v = math.sqrt(1.0 + (b * c["w"]) ** 2)
    delta = c["tau"] + b*c["l1"] + b*b*c["l2"]/2.0 + b**3*c["l3"]/6.0
    trial_loss = (c["tau"]*v*v/a**2 + b*c["t3"] + b*b*(c["l2"]*c["w"]**2/2.0 + c["l3"]*c["w"]/3.0 + c["l4"]*v*v/24.0) + b**3*c["l3"]*c["w"]**2/6.0)
    base = (min(0.0, c["projected"]) - FLOATING_MARGIN)/a**2 - c["linear_norm"]/a + c["k"] - trial_loss
    remainder = c["e0"]/a + c["e1"] + b*b*c["e3"] + b**3*(c["l3"]*c["w"]/6.0 + c["l4"]*v/24.0) + c["tau"]*v/a
    complement = c["g"] - delta
    result = {"a": a, "b": b, "l3": c["l3"], "l4": c["l4"], "trial_loss": trial_loss, "base": base, "complement_lower": complement}
    if c["g"] <= 0 or complement <= 0:
        result.update(positive=False, normalized_lower_coefficient=None, limit_branch="positive_complement")
        return result
    weighted_e = b*c["weighted_e2"] + remainder/math.sqrt(c["g"])
    coefficient = base - weighted_e*weighted_e/(1.0-delta/c["g"])
    result.update(positive=coefficient > 0, normalized_lower_coefficient=coefficient, limit_branch=None if coefficient > 0 else "schur_coefficient")
    return result


def _constants(report):
    row = _rows(report)[0]
    return {key: float(row[key]) for key in CONSTANT_KEYS}


def _endpoint(a, upper, constants, quantum=QUANTUM):
    def good(x):
        return row_coefficients(a, x, constants)["positive"] is True
    if not good(a):
        raise ValueError("weak-radius row is not positive")
    lo, hi = a, upper
    if good(hi):
        raise ValueError("endpoint bracket is not a failure bracket")
    for _ in range(90):
        mid = (lo + hi)/2.0
        if good(mid): lo = mid
        else: hi = mid
    rounded = math.floor(lo/quantum + 1e-12)*quantum
    while rounded >= a and not good(rounded): rounded -= quantum
    return {"raw": lo, "rounded": rounded, "row": row_coefficients(a, rounded, constants), "next_row": row_coefficients(a, rounded+quantum, constants)}


def analyze(paths, quantum=QUANTUM):
    loaded, weak = validate_reports(paths)
    results = []
    for path, report, aperture, rows in loaded:
        constants = _constants(report)
        old_signs = [row["positive"] for row in rows]
        new_rows = [row_coefficients(row["a"], row["b"], constants) for row in rows]
        signs = [row["positive"] for row in new_rows]
        endpoint = _endpoint(weak, max(0.05, 2*weak), constants, quantum)
        conservative = row_coefficients(weak, CONSERVATIVE_ENDPOINT, constants)
        results.append({"n": report["n"], "m": 96, "aperture_order": aperture, "source_report": "reports/" + path.name,
                        "source_normalized_lf_sha256": normalized_sha256(path), "old_l3": constants["l3"], "old_l4": constants["l4"],
                        "new_l3": constants["l3"]*SCALE, "new_l4": constants["l4"]*SCALE, "row_sign_audit": {"old_positive_count": sum(old_signs), "new_positive_count": sum(signs), "actual_sign_changes": sum(a != b for a,b in zip(old_signs, signs)), "inconsistencies": sum(row["positive"] != (row["normalized_lower_coefficient"] > 0) for row in new_rows if row["normalized_lower_coefficient"] is not None)},
                        "endpoint": endpoint, "at_conservative_endpoint": conservative})
    common = min(item["endpoint"]["rounded"] for item in results)
    constants_by_n = {report["n"]: _constants(report) for path, report, aperture, rows in loaded}
    for item in results:
        c = constants_by_n[item["n"]]
        item["common_rounded_row"] = row_coefficients(weak, common, c)
    return {"weak_radius": weak, "results": results, "common_rounded_conditional_radius": common}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n21", type=Path, default=Path("reports/bressloff-translation-weighted.json"))
    parser.add_argument("--n27", type=Path, default=Path("reports/bressloff-translation-27.json"))
    parser.add_argument("--n33", type=Path, default=Path("reports/bressloff-translation-33.json"))
    parser.add_argument("--out", type=Path, default=Path("reports/bressloff-translation-moment.json"))
    args = parser.parse_args()
    result = analyze([args.n21, args.n27, args.n33])
    output = {"format": "bressloff-translation-moment-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001", "implementation_status": "independent analytical aperture-moment audit", "public_claim_level": "conditional finite arithmetic bound only", "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False, "scale": SCALE, "bound_method": "|cos|^p <= cos^2 for p=3,4. The shifted weighted cos^2 mean is bounded from the exact integral mean plus a degree-20 complex-exponential Taylor remainder", "normalization": {"gauss_weight_sum_target": 2.0, "half_weight_sum_target": 1.0, "production_schedule_orders": PRODUCTION_SCHEDULE, "taylor_degree": TAYLOR_DEGREE, "alpha": ALPHA, "omitted_remainder_per_node": TAYLOR_REMAINDER, "integral_and_quadrature_remainder_before_quarter_factor": 4.0 * TAYLOR_REMAINDER, "integral_mean_bound": INTEGRAL_MEAN_BOUND, "exact_gauss_bound": EXACT_GAUSS_BOUND, "finite_floating_allowance": FLOATING_ALLOWANCE, "finite_gauss_bound": FINITE_GAUSS_BOUND, "conservative_bound": CONSERVATIVE_GAUSS_BOUND, "derivation": "Gauss integrates the degree-20 Taylor polynomial exactly. Each remainder has modulus at most R = alpha^21/21!. The integral and the quadrature each have mass two, so their difference contributes at most 4R. The cos^2 average includes one quarter of that difference. The floating allowance is assumed."}, "affected_terms": ["l3", "l4"], "unchanged_terms": ["l1", "l2", "tau", "T3", "E2", "E3", "weighted_E2", "original absolute Weyl denominator", "fixed stored gap and projection constants"], "source_checks": [{"path": x["source_report"], "normalized_lf_sha256": x["source_normalized_lf_sha256"]} for x in result["results"]], **result, "limits": ["fixed stored N21/N27/N33 M96 reports", "finite aperture orders only", "production schedule orders are checked; N33=9*n is coincidental, not the schedule rule", "full smooth symbol derivative bound; tau remains separate", "conditional sufficient-bound radius, not stability or continuum coverage", "no field arrays, solves, or eigensolves"], "reproducible_cli": "python tools/bressloff_translation_moment.py --n21 reports/bressloff-translation-weighted.json --n27 reports/bressloff-translation-27.json --n33 reports/bressloff-translation-33.json --out reports/bressloff-translation-moment.json"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
