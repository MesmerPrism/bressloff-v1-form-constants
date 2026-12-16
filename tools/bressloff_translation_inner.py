"""Report-only inner-radius extension for the generated Figure 38 studies."""
import argparse
import json
import math
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

MARGIN = 5e-12
FIXED_OUTER = 7e-5
PRIOR_INNER = 7e-5
PRIOR_OUTER = 4.5e-4
WEAK_RADIUS = 0.009859479091980988
PARITY_FIELD_SHA256 = "7f3e6ba1433be985fcf1759e0e823d1db5b97f03a967708144f7f3e549c5752a"
WEIGHTED_FIELD_SHA256 = "6e07fe178c6fac89faf689cf6b87624a2e9a9a60b086a9d2b0a1847a77b66b63"
SHIFT = (0.009003755154396532, 0.004017676080134898)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _close(a, b, tol=1e-14):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def validate_inputs(parity, weighted):
    required = ("model_family", "source_key", "rights_status", "calibration_claim_allowed", "stability_claim_allowed")
    if parity.get("format") != "bressloff-translation-parity-v2" or weighted.get("format") != "bressloff-translation-weighted-v1":
        raise ValueError("unexpected report format")
    if parity.get("n") != 15 or parity.get("m") != 96 or weighted.get("n") != 21 or weighted.get("m") != 96:
        raise ValueError("unexpected grid dimensions")
    if parity.get("model_family") != weighted.get("model_family") or parity.get("source_key") != weighted.get("source_key"):
        raise ValueError("model/source metadata disagree")
    if any(parity.get(k) != weighted.get(k) for k in required[2:]):
        raise ValueError("claim or rights metadata disagree")
    if parity.get("calibration_claim_allowed") or parity.get("stability_claim_allowed"):
        raise ValueError("input permits a forbidden claim")
    evidence = weighted["control"]["evidence"]
    if not _close(evidence["floating_margin"], MARGIN, 0.0):
        raise ValueError("primary floating margin changed")
    if parity["input"].get("sha256") != PARITY_FIELD_SHA256 or weighted["input"].get("sha256") != WEIGHTED_FIELD_SHA256:
        raise ValueError("input field hash is not the pinned generated field")
    if weighted["input"].get("shape") != [21, 21, 96] or parity["input"].get("shape") != [15, 15, 96]:
        raise ValueError("unexpected field shape")
    if not parity["control"]["weyl_ordering_satisfied"] or not weighted["control"]["weyl_ordering_satisfied"] or not weighted["control"]["evidence"]["weyl_ordering"]:
        raise ValueError("a reference lacks Weyl ordering")
    shift = parity["parity"]["verified_shift"]
    if shift["native_shift"] != list(SHIFT) or not _close(shift["radius"], WEAK_RADIUS, 0.0) or not _close(weighted["weak_radius"], WEAK_RADIUS, 0.0):
        raise ValueError("shift or weak radius changed")
    return evidence


def constants(weighted, allowance=MARGIN):
    c = weighted["control"]
    row = c["annulus_rows"][0]
    e = c["evidence"]
    names = ("g", "k", "projected", "linear_norm", "e0", "e1", "w", "tau", "l1", "l2", "l3", "l4", "t3", "e2", "e3", "weighted_e2")
    out = {name: float(row[name]) for name in names}
    out["allowance"] = float(allowance)
    out["floating_margin"] = float(e["floating_margin"])
    return out


def _spectral_norm_2x2(x):
    a, b, c, d = map(float, (x[0][0], x[0][1], x[1][0], x[1][1]))
    s = a*a + b*b + c*c + d*d
    det = (a*d - b*c) ** 2
    return math.sqrt(max(0.0, (s + math.sqrt(max(0.0, s*s - 4.0*det))) / 2.0))


def _parity_projected_min(block):
    a = float(block[0][0]); d = float(block[1][1])
    b = (float(block[0][1]) + float(block[1][0])) / 2.0
    return (a + d) / 2.0 - math.sqrt(((a - d) / 2.0)**2 + b*b)


def parity_constants(parity, allowance=MARGIN):
    control, bounds = parity["control"], parity["parity"]["trial_bounds"]
    linear_norm = math.sqrt(sum(_spectral_norm_2x2(x)**2 for x in control["linear_congruence_coefficients"]))
    out = {"g0": float(control["g_after_basis_defect"]), "projected": _parity_projected_min(control["ordinary_low_projected_block"]),
           "linear_norm": linear_norm, "k": float(control["annulus_rows"][0]["angular_enclosure"]["enclosed_lower"]),
           "e0": float(control["e0_basis_defect"]), "e1": float(control["e1_derivative_defect"]),
           "tau": float(control["wider_cutoff_tail_tau"]), "l1": float(control["multiplier_bounds"]["l1"]),
           "l2": float(control["multiplier_bounds"]["l2"]), "l3": float(control["multiplier_bounds"]["l3"]),
           "l4": float(bounds["l4_diagonal_bound"]), "w": float(bounds["w_norm"]),
           "e2": float(bounds["E2_bound"]), "t3": float(bounds["T3_bound"]), "allowance": float(allowance)}
    return out


def parity_row_from_constants(c, a, b, allowance=MARGIN):
    a, b = float(a), float(b); v = math.sqrt(1.0 + (b*c["w"])**2)
    complement = c["g0"] - c["tau"] - b*c["l1"] - b*b*c["l2"]/2.0 - c["l3"]*b**3/6.0
    if complement <= 0.0:
        return {"a": a, "b": b, "status": "failed", "new_coefficient": None, "complement_lower": complement}
    remainder = b*b*(c["l2"]*c["w"]/2.0 + c["l3"]*v/6.0)
    e = c["e0"]/a + c["e1"] + b*c["e2"] + remainder + c["tau"]*v/a
    trial = c["tau"]*v*v/a**2 + b*c["t3"] + b*b*(c["l2"]*c["w"]**2/2.0 + c["l3"]*c["w"]/3.0 + c["l4"]*v*v/24.0) + b**3*c["l3"]*c["w"]**2/6.0
    base = (min(0.0, c["projected"]) - allowance)/a**2 - c["linear_norm"]/a + c["k"] - trial
    penalty = e*e/complement
    return {"a": a, "b": b, "status": "valid", "v_b": v, "complement_lower": complement,
            "E_over_r_upper": e, "trial_loss": trial, "base": base, "schur_penalty": penalty,
            "new_coefficient": base-penalty, "positive": base-penalty > 0.0}


def _grid_budget(c, row, a, b, key):
    return {"grid": key, "a": a, "b": b, "measured_projected_intercept": c["projected"], "numerical_margin": MARGIN,
            "linear_loss": c["linear_norm"]*a, "curvature_gain": c["k"]*a*a, "trial_loss": row["trial_loss"]*a*a,
            "schur_loss": row.get("schur_penalty", row.get("weighted_schur_penalty"))*a*a, "units": "unscaled lower-bound numerator"}


def row_from_constants(c, a, b, allowance=MARGIN):
    a, b = float(a), float(b)
    v = math.sqrt(1.0 + (b * c["w"]) ** 2)
    delta = c["tau"] + b*c["l1"] + b*b*c["l2"]/2.0 + b**3*c["l3"]/6.0
    trial = (c["tau"]*v*v/a**2 + b*c["t3"] + b*b*(c["l2"]*c["w"]**2/2.0 + c["l3"]*c["w"]/3.0 + c["l4"]*v*v/24.0) + b**3*c["l3"]*c["w"]**2/6.0)
    base = (min(0.0, c["projected"]) - allowance)/a**2 - c["linear_norm"]/a + c["k"] - trial
    old_e = c["e0"]/a + c["e1"] + b*c["e2"] + b*b*(c["l2"]*c["w"]/2.0 + c["l3"]*v/6.0) + c["tau"]*v/a
    remainder = c["e0"]/a + c["e1"] + b*b*c["e3"] + b**3*(c["l3"]*c["w"]/6.0 + c["l4"]*v/24.0) + c["tau"]*v/a
    complement = c["g"] - delta
    if complement <= 0.0:
        return {"a": a, "b": b, "status": "failed", "old_coefficient": None, "new_coefficient": None, "complement_lower": complement}
    old_penalty = old_e**2 / complement
    weighted_e = b*c["weighted_e2"] + remainder/math.sqrt(c["g"])
    new_penalty = weighted_e**2 / (1.0 - delta/c["g"])
    return {"a": a, "b": b, "status": "valid", "v_b": v, "Delta": delta, "trial_loss": trial, "base": base,
            "old_E_over_r_upper": old_e, "weighted_E_over_r_upper": weighted_e, "old_schur_penalty": old_penalty,
            "weighted_schur_penalty": new_penalty, "old_coefficient": base-old_penalty,
            "new_coefficient": base-new_penalty, "complement_lower": complement,
            "positive": (base-old_penalty > 0.0 and base-new_penalty > 0.0)}


def weighted_new_row(c, a, b, allowance=MARGIN):
    row = row_from_constants(c, a, b, allowance)
    row["positive"] = row["new_coefficient"] is not None and row["new_coefficient"] > 0.0
    return row


def _rounded_up(x):
    return math.ceil((x - 1e-15) * 1_000_000.0) / 1_000_000.0


def analyze_dicts(parity, weighted, pause):
    if Path(pause).exists():
        raise RuntimeError("PAUSE marker present")
    evidence = validate_inputs(parity, weighted)
    pc, wc = parity_constants(parity), constants(weighted)
    parity_rows = parity["parity"]["parity_formula_annuli"]
    if len(parity_rows) != 24: raise ValueError("parity reference must contain 24 rows")
    parity_replay = []
    for stored in parity_rows:
        got = parity_row_from_constants(pc, stored["a"], stored["b"])
        if not _close(got["new_coefficient"], stored["normalized_lower_coefficient"]): raise ValueError("parity row formula replay mismatch")
        if got["complement_lower"] <= 0.0 or got["positive"] != stored["certificate_positive"]: raise ValueError("parity sign or complement mismatch")
        parity_replay.append({"a": stored["a"], "b": stored["b"], "computed": got["new_coefficient"], "stored": stored["normalized_lower_coefficient"]})
    weighted_rows = weighted["control"]["annulus_rows"][:4] + weighted["control"]["geometric_grid_rows"][:20]
    if len(weighted_rows) != 24: raise ValueError("weighted reference must contain 24 aligned rows")
    weighted_replay = []
    for index, stored in enumerate(weighted_rows):
        if index >= 4 and (not _close(stored["a"], parity_rows[index]["a"]) or not _close(stored["b"], parity_rows[index]["b"])): raise ValueError("grid replay linkage mismatch")
        got = row_from_constants(wc, stored["a"], stored["b"], MARGIN)
        if not (_close(got["old_coefficient"], stored["old_normalized_lower_coefficient"]) and _close(got["new_coefficient"], stored["normalized_lower_coefficient"])): raise ValueError("weighted row formula replay mismatch")
        if got["complement_lower"] <= 0.0 or (got["new_coefficient"] > 0.0) != stored["positive"]: raise ValueError("weighted sign or complement mismatch")
        weighted_replay.append({"a": stored["a"], "b": stored["b"], "computed_old": got["old_coefficient"], "computed_new": got["new_coefficient"]})
    def run_grid(name, c, fn):
        def bisect_grid(allowance):
            low, high = 1e-10, FIXED_OUTER; fail, success = fn(c, low, FIXED_OUTER, allowance), fn(c, high, FIXED_OUTER, allowance)
            if not success["positive"]: return {"status": "failed_bracket", "failed": fail, "successful": success}
            for _ in range(80):
                mid = (low+high)/2.0
                if fn(c, mid, FIXED_OUTER, allowance)["positive"]: high = mid
                else: low = mid
            return {"status": "successful_bracket", "failed": fn(c, low, FIXED_OUTER, allowance), "successful": fn(c, high, FIXED_OUTER, allowance)}
        primary = bisect_grid(MARGIN); endpoint = _rounded_up(primary["successful"]["a"]) if primary["status"] == "successful_bracket" else None
        return {"grid": name, "bracket": primary, "rounded_inner_endpoint": endpoint,
                "rounded_row": fn(c, endpoint, FIXED_OUTER, MARGIN) if endpoint else None,
                "allowances": {str(x): (lambda z: {"bracket": z, "rounded_inner_endpoint": _rounded_up(z["successful"]["a"]) if z["status"] == "successful_bracket" else None})(bisect_grid(x)) for x in (1e-11, 2e-11)}}
    n15, n21 = run_grid("n15_parity", pc, parity_row_from_constants), run_grid("n21_weighted", wc, weighted_new_row)
    if n15["bracket"]["status"] != "successful_bracket" or n21["bracket"]["status"] != "successful_bracket":
        raise ValueError("both primary grid brackets must succeed")
    common = max(n15["rounded_inner_endpoint"], n21["rounded_inner_endpoint"])
    n15["shared_row"] = parity_row_from_constants(pc, common, FIXED_OUTER); n21["shared_row"] = row_from_constants(wc, common, FIXED_OUTER, MARGIN)
    return {"grid_results": {"n15_parity": {**n15, "replayed_rows": len(parity_replay), "replay": parity_replay, "budget": _grid_budget(pc,n15["shared_row"],common,FIXED_OUTER,"n15_parity")}, "n21_weighted": {**n21, "replayed_rows": len(weighted_replay), "replay": weighted_replay, "budget": _grid_budget(wc,n21["shared_row"],common,FIXED_OUTER,"n21_weighted")}}, "common_endpoint": common, "constants": {"n15_parity": pc, "n21_weighted": wc}, "evidence": evidence,
            "validation": {"parity_field_sha256": PARITY_FIELD_SHA256, "weighted_field_sha256": WEIGHTED_FIELD_SHA256, "strict_claim_flags": True,
                           "weyl_ordering": {"n15": parity["control"]["weyl_ordering_satisfied"], "n21": weighted["control"]["weyl_ordering_satisfied"]},
                           "shift": list(SHIFT), "weak_radius": WEAK_RADIUS, "linked_rows_per_grid": 24,
                           "linked_radii": {"first": [parity_rows[0]["a"], parity_rows[0]["b"]], "last": [parity_rows[-1]["a"], parity_rows[-1]["b"]]},
                           "excluded_weighted_broad_row": [weighted["control"]["annulus_rows"][4]["a"], weighted["control"]["annulus_rows"][4]["b"]]},
            "provenance": {"parity_input_sha256": parity["input"]["sha256"], "weighted_input_sha256": weighted["input"]["sha256"], "margin": MARGIN, "conditional_fixed_grid_only": True}}


def analyze(parity_path, weighted_path, pause):
    return analyze_dicts(_read(parity_path), _read(weighted_path), pause)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parity", type=Path, required=True); p.add_argument("--weighted", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--pause", type=Path, required=True)
    args = p.parse_args()
    result = analyze(args.parity, args.weighted, args.pause)
    result.update({"format": "bressloff-translation-inner-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
                   "implementation_status": "conditional fixed-grid inner-radius replay and extrapolation", "public_claim_level": "conditional finite sampled-form diagnostic",
                   "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False,
                   "false_claims": ["No claim at r=0 or outside the verified interval.", "No continuum, calibration, or stability claim.", "Larger allowances are diagnostics only; the primary allowance remains 5e-12."],
                   "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python tools/bressloff_translation_inner.py --parity reports/bressloff-translation-parity.json --weighted reports/bressloff-translation-weighted.json --out reports/bressloff-translation-inner.json --pause Figure38-123/PAUSE"})
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
