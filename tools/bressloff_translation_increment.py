"""Arithmetic conditional lower bound for the fixed-basis Schur increment."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

ADDITIVE_NOMINAL = 5e-12
ADDITIVE_COMPARISON = 1e-11
Q = 1.0036017573926368
ANGULAR_SHIFT = 0.000037
EXPECTED = {
    "bressloff-translation-weighted.json": (21, "bressloff-translation-weighted-v1", "5069d3a221f9c696dd0e8aff44f443ab661919e44f5808642462545473b68e97"),
    "bressloff-translation-27.json": (27, "bressloff-translation-weighted-27-v1", "18e9a0570178983a73188987cf11fc027ad9ef1d778e24e4710b5ade64fd8c5f"),
    "bressloff-translation-33.json": (33, "bressloff-translation-weighted-33-v1", "e1caff7232c6d4d5535e324a8faf25503259f5ec4882de7f13a6ec83aea2f959"),
}
CONSTANTS = ("k", "projected", "linear_norm", "e0", "e1", "w", "tau", "l1", "l2", "l3", "g")


def normalized_sha256(path):
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def angular_clearance(n_values=(21, 27, 33)):
    """Check every integer Fourier pair in each odd-N centered lattice."""
    per_n = {}
    for n in n_values:
        half = n // 2
        values = [abs(Q * math.sqrt(i * i - i * j + j * j) - 10.0)
                  for i in range(-half, half + 1)
                  for j in range(-half, half + 1)]
        per_n[str(n)] = min(values)
    minimum = min(per_n.values())
    residual = minimum - Q * math.sqrt(1.5) * ANGULAR_SHIFT
    window = 2.0 * (math.asin(10.0 / (10.0 + residual)) + 1e-12)
    if not residual > 0.0 or not window < math.pi:
        raise ValueError("angular padding clearance does not prove a sub-pi window")
    return {"q": Q, "radius_target": 10.0, "per_n_min_abs_clearance": per_n,
            "minimum_abs_clearance": minimum, "shift_subtraction": Q * math.sqrt(1.5) * ANGULAR_SHIFT,
            "residual_clearance": residual, "angular_window_upper": window,
            "pi": math.pi, "below_target_rule": "exact single copy below radius 10; above 10 use clearance window"}


def load_constants(paths):
    result = []
    for path in map(Path, paths):
        expected = EXPECTED.get(path.name)
        if expected is None or normalized_sha256(path) != expected[2]:
            raise ValueError(f"source hash/name mismatch: {path}")
        report = json.loads(path.read_text(encoding="utf-8"))
        if (report.get("format"), report.get("n"), report.get("m")) != (expected[1], expected[0], 96):
            raise ValueError(f"source identity mismatch: {path}")
        control = report.get("control", {})
        rows = control.get("annulus_rows", []) + control.get("geometric_grid_rows", [])
        if not rows or not control.get("weyl_ordering_satisfied"):
            raise ValueError(f"missing accepted control rows: {path}")
        row = rows[0]
        if any(not isinstance(row.get(key), (int, float)) or not math.isfinite(row[key]) for key in CONSTANTS):
            raise ValueError(f"nonfinite stored constant: {path}")
        control_audit = {"basis_defect_e0": float(control.get("basis_defect")),
                         "weyl_rhs": float(control.get("initial_weyl_rhs")),
                         "weyl_ordering_satisfied": bool(control.get("weyl_ordering_satisfied")),
                         "g_is_weyl_rhs_minus_e0": math.isclose(float(row["g"]), float(control["initial_weyl_rhs"]) - float(row["e0"]), rel_tol=0.0, abs_tol=2e-15)}
        if control_audit["basis_defect_e0"] < 0.0 or control_audit["weyl_rhs"] <= 0.0 or not control_audit["g_is_weyl_rhs_minus_e0"]:
            raise ValueError(f"failed accepted Weyl/basis-defect guard: {path}")
        result.append({"n": expected[0], "source": path.name, "sha256": expected[2], "control_audit": control_audit, **{key: float(row[key]) for key in CONSTANTS}})
    return result


def bound(a, b, constants, additive=ADDITIVE_NOMINAL):
    """Return the normalized r^2 lower coefficient, with r in [a,b]."""
    if not (0.0 < a <= b):
        raise ValueError("require 0 < a <= b")
    c = dict(constants)
    for key in ("linear_norm", "e0", "e1", "w", "l1", "l2", "l3"):
        c[key] += additive
    c["k"] -= additive
    c["g"] -= additive
    c["tau"] *= 2.0
    x = c["e0"] / c["g"]
    u = math.sqrt(1.0 + x * x)
    v = u + b * c["w"]
    gamma = c["g"] - c["tau"] - b * c["l1"] - b * b * c["l2"] / 2.0 - b ** 3 * c["l3"] / 6.0
    first = c["linear_norm"] + 2.0 * x * c["e1"] + c["l1"] * x * x
    second = c["k"] - c["l2"] * (x + x * x / 2.0) - 2.0 * c["w"] * c["l1"] * x
    cubic_loss = b * (c["l1"] * c["w"] ** 2 + c["l2"] * u * c["w"] + b * c["l2"] * c["w"] ** 2 / 2.0 + c["l3"] * v * v / 6.0)
    tail_loss = c["tau"] * v * v / (a * a)
    residual_over_r = c["e1"] + c["l1"] * x + b * (c["l2"] * v / 2.0 + c["l1"] * c["w"] + b * c["l3"] * v / 6.0) + c["tau"] * v / a
    penalty = residual_over_r * residual_over_r / gamma if gamma > 0.0 else math.inf
    coefficient = second - first / a - cubic_loss - tail_loss - penalty
    return {"a": a, "b": b, "additive_inflation": additive, "tau_multiplier": 2.0,
            "x": x, "u": u, "v": v, "gamma": gamma, "first_coeff_upper": first,
            "second_coeff_lower": second, "cubic_trial_loss": cubic_loss, "tail_loss": tail_loss,
            "residual_over_r_upper": residual_over_r, "complement_penalty": penalty,
            "normalized_lower_coefficient": coefficient, "lower_increment_at_a": a * a * coefficient,
            "positive": bool(gamma > 0.0 and coefficient > 0.0)}


def analyze(paths, a, b):
    constants = load_constants(paths)
    clearance = angular_clearance()
    widths = []
    for item in constants:
        nominal = bound(a, b, item, ADDITIVE_NOMINAL)
        comparison = bound(a, b, item, ADDITIVE_COMPARISON)
        widths.append({"n": item["n"], "source": item["source"], "source_sha256": item["sha256"], "control_audit": item["control_audit"], "nominal": nominal, "additive_1e-11": comparison,
                       "original_absolute_annulus": {"stored_margin": 5e-12, "at_a_divided_by_a2": 5e-12 / (a * a)}})
    return clearance, widths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n21", type=Path, required=True)
    parser.add_argument("--n27", type=Path, required=True)
    parser.add_argument("--n33", type=Path, required=True)
    parser.add_argument("--a", type=float, default=1e-8)
    parser.add_argument("--b", type=float, default=3.7e-5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.a < 1e-8 or args.b > 3.7e-5:
        raise ValueError("requested range must lie within 1e-8 <= a <= b <= 3.7e-5")
    clearance, rows = analyze([args.n21, args.n27, args.n33], args.a, args.b)
    output = {"format": "bressloff-translation-increment-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
              "implementation_status": "arithmetic fixed-basis two-mode Schur increment audit", "public_claim_level": "conditional finite all-direction bound only",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False,
              "n_values": [21, 27, 33], "m": 96, "a": args.a, "b": args.b,
              "method": "V=U-rW with archived approximate W; H0 actual clipped; Taylor expansion of the fully unclipped quadrature plus arbitrary two-sided tau clipping defect; no support/parity or exact derivative assumption; arithmetic only.",
              "representation_hypotheses": {"real_symmetric": "Finite Fourier representation is real symmetric because the field and slopes are even; complexification uses adjoints and the same self-adjoint compression.", "basis": "T is exact orthonormal and Q is the complementary inclusion, so QQ*=I-TT* and ||Q*H0T||=||QQ*H0T||<=e0 by the accepted _project control.", "weyl": "The accepted controls provide a coercive complement RHS and basis defect; g is checked as Weyl RHS minus e0, with stored Weyl ordering required.", "stored_inequalities": "Stored F and k are converted to upper/lower inequalities with explicit losses; they are not treated as exact displaced identities.", "fixed_basis": "U=T+QX is exact algebraically, while W is archived approximate data and is not an exact derivative."},
              "derivation": {"F": "F(T,W)=T*H'T-W*H0T-T*H0W; replacing T by U changes F by X*Q*(H'T-H0W)+adjoint+X*Q*H'QX, bounded by 2*x*e1+l1*x^2.", "k": "The trial second coefficient changes by at most l2*(x+x^2/2)+2*w*l1*x; directional F,e1,w use contraction Cauchy-Schwarz on ordered block spectral norms, and k uses the _circle minimum eigenvalue minus pi/65536*hypot(||B||,||C||) grid-gap loss.", "schur": "For a self-adjoint block matrix, exact Schur cancellation leaves the complement residual penalty with the displaced coercive denominator gamma, not fixed g; fixed absolute arithmetic allowance is only compared separately."},
              "cutoff_bound": {"unclipped_first": "Taylor-expand the fully unclipped quadrature at every shift, then add the actual-minus-full difference at shift and zero.", "omitted_sum_each": "<= 0.1*2*exp(-50) because the weights sum to 2", "tau_formula": ".4*exp(-50)*mu*slope_max^2", "usage": "tau is included in gamma, the graph residual, and the trial tail loss; analytic tau is doubled in both reported error cases."},
              "angular_clearance": clearance,
              "error_assumptions": {"new_coefficient_level": "All stored upper constants are inflated additively by 5e-12 (and comparison 1e-11); stored lower g and k are reduced additively by the same amount.", "analytic_tau": "Stored analytic tau is multiplied by 2, not additively inflated.", "old_absolute_annulus": "The original 5e-12 absolute annulus allowance is retained only as an explicit comparison; it is not subtracted again from this coefficient-level bound."},
              "formula": {"gamma": "g-tau-b*l1-b^2*l2/2-b^3*l3/6", "x": "e0/g", "u": "sqrt(1+x^2)", "v": "u+b*w", "first": "linear_norm+2*x*e1+l1*x^2", "second": "k-l2*(x+x^2/2)-2*w*l1*x", "cubic_loss": "b*(l1*w^2+l2*u*w+b*l2*w^2/2+l3*v^2/6)", "tail_loss": "tau*v^2/a^2", "residual": "e1+l1*x+b*(l2*v/2+l1*w+b*l3*v/6)+tau*v/a", "bound": "D(q)-D(0) >= r^2*(second-first/a-cubic_loss-tail_loss-residual^2/gamma), r in [a,b]"},
              "widths": rows,
              "limitations": ["Conditional on accepted finite M96 reports, their Weyl ordering, fixed basis, clipped H0, and stored constants.", "The angular result guards duplicate-node padding; it does not assert that individual projected terms never cross.", "No absolute sign claim, stability claim, neutrality claim, continuum claim, or exact all-angle theorem beyond the stated finite norm bound.", "W is archived approximate data, not an exact derivative; measured constants remain hypotheses."],
              "reproducible_cli": "$env:OPENBLAS_NUM_THREADS=\"1\"; $env:OMP_NUM_THREADS=\"1\"; $env:MKL_NUM_THREADS=\"1\"; python tools/bressloff_translation_increment.py --n21 <accepted-N21.json> --n27 <accepted-N27.json> --n33 <accepted-N33.json> --a 1e-8 --b 3.7e-5 --out reports/bressloff-translation-increment.json"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
