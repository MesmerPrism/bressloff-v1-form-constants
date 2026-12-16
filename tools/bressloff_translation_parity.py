"""Parity-aware finite N15/M96 translation diagnostic.

The cubic term retains the measured symmetry defects. Spatial parity is
reported separately. The conditional bounds apply to one finite field.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

import bressloff_translation_window as old
from bressloff_angular_rate import SHIFT

WEAK_SHIFT_RADIUS = float(np.linalg.norm(np.asarray(SHIFT, dtype=float)))
LOG_BANDS = tuple(float(x) for x in np.geomspace(1.0e-4, WEAK_SHIFT_RADIUS, 10))


def inversion_split(value):
    """Return inversion-even and inversion-odd parts of a spatial array."""
    value = np.asarray(value, dtype=float)
    if value.ndim < 2:
        raise ValueError("inversion requires two spatial axes")
    # Unshifted FFT layout. Inversion fixes the zero mode on both axes.
    indices = [(-np.arange(n)) % n for n in value.shape[:2]]
    inverted = value[np.ix_(*indices)]
    return 0.5 * (value + inverted), 0.5 * (value - inverted)


def gaussian_fourth_scalar(t):
    t = np.asarray(t, dtype=float)
    return (t ** 4 - 6.0 * t ** 2 + 3.0) * np.exp(-0.5 * t ** 2)


def sharp_gaussian_fourth_maximum():
    """Exact scalar sup, checking stationary points and the limiting tail."""
    candidates = np.array([0.0, math.sqrt(5.0 - math.sqrt(10.0)),
                           math.sqrt(5.0 + math.sqrt(10.0))])
    return float(np.max(np.abs(gaussian_fourth_scalar(candidates))))


def fourth_directional_diagonal_bound():
    # Full native chain requested by the verified finite diagnostic.
    return float(0.1 * 2.0 * 82.0 * sharp_gaussian_fourth_maximum() *
                 (old.Q * math.sqrt(1.5)) ** 4)


def uniform_tensor_norm_bound(tensor):
    """sqrt(sum of squared operator norms over all ordered derivative indices)."""
    tensor = np.asarray(tensor, dtype=float)
    if tensor.ndim < 2 or tensor.shape[-2:] != (2, 2) or not np.isfinite(tensor).all():
        raise ValueError("tensor must end in finite 2x2 matrices")
    return float(np.sqrt(sum(np.linalg.norm(block, ord=2) ** 2
                             for block in tensor.reshape(-1, 2, 2))))


def cubic_trial_tensor(u, h3, w, h2, h1):
    """Exact ordered-index cubic tensor for V=U-r W(d)."""
    u, h3, w, h2, h1 = map(lambda x: np.asarray(x, dtype=float), (u, h3, w, h2, h1))
    if u.shape != (2, 2) or w.shape != (2, 2, 2) or h1.shape != (2, 2, 2):
        raise ValueError("invalid cubic trial shapes")
    result = np.zeros((2, 2, 2, 2, 2), dtype=float)
    for i, j, k in np.ndindex(2, 2, 2):
        result[i, j, k] = h3[i, j, k] / 6.0
        for wi, hjk in ((i, (j, k)), (j, (i, k)), (k, (i, j))):
            result[i, j, k] -= (w[wi].T @ h2[hjk] @ u + u.T @ h2[hjk] @ w[wi]) / 6.0
        result[i, j, k] += w[i].T @ h1[j] @ w[k]
        result[i, j, k] = (result[i, j, k] + result[i, j, k].T) / 2.0
    return result


def merge_positive_intervals(rows):
    """Merge only adjacent intervals whose all-angle certificates are positive."""
    positive = sorted((float(row["a"]), float(row["b"])) for row in rows
                      if bool(row.get("certificate_positive", row.get("positive", False))))
    merged = []
    for a, b in positive:
        if merged and a <= merged[-1][1] + 1.0e-15:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def parity_trial_terms(value, basis):
    """Split trial data and retain, rather than discard, odd leakage."""
    value = np.asarray(value, dtype=float)
    basis = np.asarray(basis, dtype=float)
    flat = value.reshape(-1)
    if basis.ndim != 2 or basis.shape[0] != flat.size:
        raise ValueError("basis must have one row per flattened trial value")
    even, odd = inversion_split(value if value.ndim >= 2 else flat[:, None])
    even_flat, odd_flat = even.reshape(-1), odd.reshape(-1)
    projected_even = basis @ (basis.T @ even_flat)
    projected_odd = basis @ (basis.T @ odd_flat)
    residual = odd_flat - projected_odd
    return {"even": float(np.linalg.norm(even_flat)),
            "odd_leakage_norm": float(np.linalg.norm(projected_odd)),
            "odd_complement_norm": float(np.linalg.norm(residual)),
            "retained_residual_norm": float(np.linalg.norm(odd_flat)),
            "projected_even_norm": float(np.linalg.norm(projected_even))}


def _inversion_permutation(size=old.N, channels=old.M):
    indices = (-np.arange(size)) % size
    grid = np.arange(size * size * channels).reshape(size, size, channels)
    return grid[np.ix_(indices, indices, np.arange(channels))].reshape(-1)


def _parity_basis_stats(basis):
    basis = np.asarray(basis, dtype=float)
    permutation = _inversion_permutation()
    reflected = basis[permutation]
    matrix = basis.T @ reflected
    signs, rotation = np.linalg.eigh((matrix + matrix.T) / 2.0)
    classified = basis @ rotation
    target = np.where(signs >= 0.0, 1.0, -1.0)
    residual = reflected @ rotation - classified * target
    return {"parity_eigenvalues": signs.tolist(),
            "classified_residual_norm": float(np.linalg.norm(residual, ord=2)),
            "classified_basis": classified,
            "permutation": permutation}


def _parity_metrics(field, control):
    spatial = np.asarray(field, dtype=float)
    even, odd = inversion_split(spatial)
    first, second = old.diagonal_derivatives((0.0, 0.0))
    first_spatial = first.reshape(old.N, old.N, old.M, 2)
    second_spatial = second.reshape(old.N, old.N, old.M, 2, 2)
    first_even, first_odd = inversion_split(first_spatial)
    second_even, second_odd = inversion_split(second_spatial)
    field_norm = max(float(np.linalg.norm(spatial)), 1.0e-300)
    operator = old.FourierOperator(field, (0.0, 0.0))
    _, basis, _ = old._ordinary_basis(operator)
    basis_stats = _parity_basis_stats(basis)
    classified = basis_stats["classified_basis"]
    action_residuals = []
    for direction in range(2):
        action = np.column_stack([old._h_derivative(operator, first[:, :, direction],
                                                    classified[:, j])
                                  for j in range(2)])
        reflected_action = action[basis_stats["permutation"]]
        parity_signs = np.asarray(basis_stats["parity_eigenvalues"], dtype=float)
        expected = -action @ np.diag(np.where(parity_signs >= 0.0, 1.0, -1.0))
        action_residuals.append(float(np.linalg.norm(reflected_action - expected, ord=2)))
    # The full cubic and E2 terms retain all components regardless of parity.
    parity_budget = max(basis_stats["classified_residual_norm"], max(action_residuals))
    return {
        "field_even_norm": float(np.linalg.norm(even)),
        "field_odd_norm": float(np.linalg.norm(odd)),
        "field_odd_relative": float(np.linalg.norm(odd) / field_norm),
        "first_derivative_odd_norm": float(np.linalg.norm(first_odd)),
        "first_derivative_even_norm": float(np.linalg.norm(first_even)),
        "second_derivative_odd_norm": float(np.linalg.norm(second_odd)),
        "second_derivative_even_norm": float(np.linalg.norm(second_even)),
        "fourth_gaussian_sup": sharp_gaussian_fourth_maximum(),
        "fourth_directional_diagonal_bound": fourth_directional_diagonal_bound(),
        "U_parity": {key: value for key, value in basis_stats.items() if key != "classified_basis" and key != "permutation"},
        "H_derivative_parity_action_residuals": action_residuals,
        "parity_budget": parity_budget,
        "trial_terms": {"retained_residual_norm": float(control["baseline_invariance_residual"]),
                         "odd_leakage_norm": parity_budget},
    }


def _diagonal_derivatives_orders(shift):
    """Analytic diagonal H multiplier derivatives through order four."""
    u, du, weights = old._geometry(shift)
    e1, e9 = np.exp(-0.5 * u * u), np.exp(-4.5 * u * u)
    f = [e1 - e9,
         -u * e1 + 9.0 * u * e9,
         (u * u - 1.0) * e1 + 9.0 * (1.0 - 9.0 * u * u) * e9,
         (3.0 * u - u ** 3) * e1 + (-243.0 * u + 729.0 * u ** 3) * e9,
         (u ** 4 - 6.0 * u ** 2 + 3.0) * e1 +
         (-243.0 + 4374.0 * u ** 2 - 6561.0 * u ** 4) * e9]
    weighted = weights[None, None, None, :]
    outputs = []
    for order in range(1, 5):
        shape = (old.N, old.N, old.M) + (2,) * order
        out = np.empty(shape, dtype=float)
        for indices in np.ndindex((2,) * order):
            product = f[order]
            for index in indices:
                product = product * du[index][None, None, :, :]
            out[(slice(None), slice(None), slice(None)) + indices] = 0.1 * np.sum(
                weighted * product, axis=3)
        outputs.append(out.reshape(old.N * old.N, old.M, *([2] * order)))
    return outputs


def _fresh_trial_bounds(field):
    """Build projected E2/T3 tensors from fresh window-helper solves."""
    operator = old.FourierOperator(field, (0.0, 0.0))
    _, basis, _ = old._ordinary_basis(operator)
    first_diag, second_diag, third_diag, fourth_diag = _diagonal_derivatives_orders((0.0, 0.0))
    first = np.empty((2, basis.shape[0], 2))
    for i in range(2):
        first[i] = np.column_stack([old._h_derivative(operator, first_diag[:, :, i], basis[:, k])
                                    for k in range(2)])
    relaxed, solve_residual, solved = old._relaxed_quadratic(operator, basis, first, second_diag)
    w = np.asarray([old._project(basis, solved[i]) for i in range(2)])
    # Assemble the matrix-valued ordered T3 tensor and retain the actual norms
    # of the four projected E2 matrix entries separately.
    e2_norms = np.empty((2, 2), dtype=float)
    t3 = np.empty((2, 2, 2, 2, 2), dtype=float)
    for i, j, k in np.ndindex(2, 2, 2):
        h3_block = basis.T @ np.column_stack([old._h_derivative(
            operator, third_diag[:, :, i, j, k], basis[:, q]) for q in range(2)])
        t3[i, j, k] = h3_block / 6.0
        for wi, hjk in ((i, (j, k)), (j, (i, k)), (k, (i, j))):
            h2u = basis.T @ np.column_stack([old._h_derivative(
                operator, second_diag[:, :, hjk[0], hjk[1]], basis[:, q]) for q in range(2)])
            wu = basis.T @ w[wi]
            t3[i, j, k] -= (wu.T @ h2u + h2u.T @ wu) / 6.0
        left = w[i].T @ np.column_stack([old._h_derivative(
            operator, first_diag[:, :, j], w[k, :, q]) for q in range(2)])
        t3[i, j, k] += left
    for j, k in np.ndindex(2, 2):
        residual = np.column_stack([
            old._project(basis, 0.5 * old._h_derivative(
                operator, second_diag[:, :, j, k], basis[:, q]) -
                old._h_derivative(operator, first_diag[:, :, j], w[k, :, q]))
            for q in range(2)])
        e2_norms[j, k] = np.linalg.norm(residual, ord=2)
    return {"T3": t3, "T3_bound": uniform_tensor_norm_bound(t3),
            "E2_entry_norms": e2_norms,
            "E2_bound": float(np.linalg.norm(e2_norms.ravel())),
            "solve_residual": float(solve_residual),
            "w_norm": float(np.sqrt(sum(np.linalg.norm(w[i], ord=2) ** 2 for i in range(2)))),
            "l4_diagonal_bound": float(old.MU * operator.upper ** 2 * fourth_directional_diagonal_bound()),
            "basis": basis, "W": w}


def _h3_centered_difference_controls():
    rows = []
    for angle in (0.0, 0.37, 1.11):
        direction = np.array([math.cos(angle), math.sin(angle)])
        step = 1.0e-5
        plus = _diagonal_derivatives_orders(step * direction)[1]
        minus = _diagonal_derivatives_orders(-step * direction)[1]
        analytic = _diagonal_derivatives_orders((0.0, 0.0))[2]
        directional = sum(direction[i] * direction[j] * direction[k] * analytic[:, :, i, j, k]
                          for i, j, k in np.ndindex(2, 2, 2))
        observed_tensor = (plus - minus) / (2.0 * step)
        observed = sum(direction[i] * direction[j] * observed_tensor[:, :, i, j]
                       for i, j in np.ndindex(2, 2))
        error = float(np.linalg.norm(observed - directional) /
                      max(np.linalg.norm(directional), 1.0e-300))
        rows.append({"angle": angle, "step": step, "relative_H3_error": error,
                     "operator_form": "S*D*S with diagonal H3 multiplier"})
    return rows


def _polynomial_trial_controls(field, control, bounds):
    operator = old.FourierOperator(field, (0.0, 0.0))
    basis = bounds["basis"]
    direction = np.array([math.cos(0.37), math.sin(0.37)])
    w_direction = sum(direction[i] * bounds["W"][i] for i in range(2))
    linear = np.asarray(control["linear_congruence_coefficients"], dtype=float)
    quadratic = np.asarray(control["quadratic_K"], dtype=float)
    cubic = np.asarray(bounds["T3"], dtype=float)
    rows = []
    for radius in (1.0e-4, 5.0e-4):
        shift = radius * direction
        trial = basis - radius * w_direction
        shifted = old.FourierOperator(field, tuple(shift))
        actual = trial.T @ np.column_stack([shifted.H(trial[:, q].reshape(shifted.size, shifted.m)).ravel()
                                            for q in range(2)])
        a0 = np.asarray(control["ordinary_low_projected_block"], dtype=float)
        first = sum(direction[i] * linear[i] for i in range(2))
        second = sum(direction[i] * direction[j] * quadratic[i, j]
                     for i, j in np.ndindex(2, 2))
        third = sum(direction[i] * direction[j] * direction[k] * cubic[i, j, k]
                    for i, j, k in np.ndindex(2, 2, 2))
        predicted = a0 + radius * first + radius ** 2 * second + radius ** 3 * third
        remainder = float(np.linalg.norm((actual - predicted + (actual - predicted).T) / 2.0, 2))
        rows.append({"radius": radius, "direction": direction.tolist(),
                     "remainder_norm": remainder, "remainder_over_r4": remainder / radius ** 4})
    return rows


def _finite_difference_rows(field, radii, pause):
    """Measure smallest eigenvalue and centered second difference at fixed radii."""
    rows = []
    for radius in radii:
        if pause.exists():
            raise RuntimeError("PAUSE marker present")
        direction = np.array([1.0, 0.0])
        values = []
        residuals = []
        for sign in (-1.0, 1.0):
            op = old.FourierOperator(field, tuple(sign * radius * direction))
            from scipy.sparse.linalg import LinearOperator, eigsh
            size = op.size * op.m
            lin = LinearOperator((size, size), matvec=lambda x, op=op: op.H(x.reshape(op.size, op.m)).ravel(), dtype=float)
            seed = np.linspace(1.0, 2.0, size)
            seed /= np.linalg.norm(seed)
            eig, vec = eigsh(lin, k=1, which="SA", v0=seed, tol=old.EIGEN_TOL,
                             ncv=32, maxiter=1000, return_eigenvectors=True)
            values.append(float(eig[0]))
            residuals.append(float(np.linalg.norm(lin @ vec[:, 0] - eig[0] * vec[:, 0])))
        rows.append({"radius": float(radius), "minus": values[0], "plus": values[1],
                     "minimum": min(values), "centered_even_difference": float(abs(values[0] - values[1])),
                     "eigsh_residuals": residuals, "max_eigsh_residual": max(residuals)})
    return rows


def _new_interval_row(a, b, control, bounds):
    a, b = float(a), float(b)
    l2 = float(control["multiplier_bounds"]["l2"])
    l3 = float(control["multiplier_bounds"]["l3"])
    l4 = float(bounds["l4_diagonal_bound"])
    w = float(bounds["w_norm"])
    tau = float(control["wider_cutoff_tail_tau"])
    v = math.sqrt(1.0 + (b * w) ** 2)
    c = float(control["g_after_basis_defect"] - tau - b * control["multiplier_bounds"]["l1"]
              - b * b * l2 / 2.0 - l3 * b ** 3 / 6.0)
    if c <= 0.0:
        return {"a": a, "b": b, "normalized_lower_coefficient": None,
                "certificate_positive": False, "complement_failure": True,
                "complement_lower": c, "v_b": v}
    e0 = float(control["e0_basis_defect"])
    e1 = float(control["e1_derivative_defect"])
    e2 = float(bounds["E2_bound"])
    e_remainder = b * b * (l2 * w / 2.0 + l3 * v / 6.0)
    e_over_r = (e0 / a + e1 + b * e2
                + e_remainder + tau * v / a)
    neglected = (tau * v * v / a ** 2 + b * float(bounds["T3_bound"])
                 + b * b * (l2 * w * w / 2.0 + l3 * w / 3.0 + l4 * v * v / 24.0)
                 + b ** 3 * l3 * w * w / 6.0)
    a0 = np.asarray(control["ordinary_low_projected_block"], dtype=float)
    linear = np.asarray(control["linear_congruence_coefficients"], dtype=float)
    linear_norm = float(np.sqrt(sum(np.linalg.norm(x, 2) ** 2 for x in linear)))
    k = float(control["annulus_rows"][0]["angular_enclosure"]["enclosed_lower"])
    coefficient = ((min(0.0, np.linalg.eigvalsh((a0 + a0.T) / 2.0)[0]) - 5.0e-12) / a ** 2
                   - linear_norm / a + k - neglected - e_over_r ** 2 / c)
    return {"a": a, "b": b, "normalized_lower_coefficient": coefficient,
            "certificate_positive": bool(coefficient > 0.0), "complement_lower": c,
            "v_b": v, "E_over_r_upper": e_over_r,
            "E2_bound": e2, "T3_bound": float(bounds["T3_bound"]),
            "neglected_VHV_after_r2": neglected, "E_over_r_remainder_after_E2": e_remainder,
            "schur_penalty": e_over_r ** 2 / c, "linear_norm": linear_norm, "k": k,
            "complement_failure": False}


def _old_interval_row(a, b, control, bounds):
    linear = np.asarray(control["linear_congruence_coefficients"], dtype=float)
    circle = control["curvature_A_B_C"]
    curvature_norm = float(np.hypot(np.linalg.norm(circle["B"], 2), np.linalg.norm(circle["C"], 2)))
    a0_min = float(np.linalg.eigvalsh(np.asarray(control["ordinary_low_projected_block"], dtype=float))[0])
    return old.annulus_lower_coefficient(
        a, b, a0_min, float(np.sqrt(sum(np.linalg.norm(x, 2) ** 2 for x in linear))),
        float(control["annulus_rows"][0]["positive_relaxed_curvature"]), curvature_norm,
        float(control["e0_basis_defect"]), float(control["e1_derivative_defect"]),
        float(control["multiplier_bounds"]["l1"]), float(control["multiplier_bounds"]["l2"]),
        float(control["multiplier_bounds"]["l3"]), float(bounds["w_norm"]),
        float(control["g_after_basis_defect"]), float(control["wider_cutoff_tail_tau"]))


def analyze(field_path, spectrum_path, gap_path, window_path, work, pause):
    if pause.exists():
        raise RuntimeError("PAUSE marker present")
    if old.sha256(field_path) != old.PUBLISHED_FIELD_SHA256:
        raise ValueError("unexpected N15 field hash")
    field = old.validate_field(np.load(field_path, allow_pickle=False))
    control = old.analyze(field, spectrum_path, gap_path, window_path, work, pause)
    parity = _parity_metrics(field, control)
    bounds = _fresh_trial_bounds(field)
    old_rows = control["annulus_rows"]
    parity_rows = []
    for row in old_rows:
        fresh = _new_interval_row(row["a"], row["b"], control, bounds)
        fresh["old_normalized_lower_coefficient"] = row["normalized_lower_coefficient"]
        parity_rows.append(fresh)
    last = float(old_rows[0]["b"])
    for upper in np.geomspace(last, WEAK_SHIFT_RADIUS, 21)[1:]:
        old_bound = _old_interval_row(last, float(upper), control, bounds)
        fresh = _new_interval_row(last, float(upper), control, bounds)
        fresh["old_normalized_lower_coefficient"] = old_bound["normalized_lower_coefficient"] if old_bound["complement_lower"] > 0 else None
        parity_rows.append(fresh)
        last = float(upper)
    parity["old_formula_annuli"] = old_rows
    parity["parity_formula_annuli"] = parity_rows
    parity["trial_bounds"] = {key: value for key, value in bounds.items()
                               if key not in ("basis", "W", "T3", "E2", "E2_entry_norms")}
    parity["cubic_tensor_T3"] = bounds["T3"].tolist()
    parity["E2_entry_norms"] = bounds["E2_entry_norms"].tolist()
    parity["H3_centered_difference_controls"] = _h3_centered_difference_controls()
    parity["polynomial_trial_remainder_controls"] = _polynomial_trial_controls(field, control, bounds)
    parity["predetermined_log_bands"] = list(np.geomspace(5.0e-4, WEAK_SHIFT_RADIUS, 21))
    parity["verified_shift"] = {"native_shift": list(map(float, SHIFT)),
                                 "radius": WEAK_SHIFT_RADIUS,
                                 "source": "bressloff_angular_rate.SHIFT"}
    parity["direct_endpoint_spot_checks"] = _finite_difference_rows(field, [5.0e-4, WEAK_SHIFT_RADIUS], pause)
    parity["connected_certified_intervals"] = merge_positive_intervals(parity_rows)
    parity["coverage_uses_direct_endpoints"] = False
    return control, parity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--spectrum", type=Path, required=True)
    parser.add_argument("--gap", type=Path, required=True)
    parser.add_argument("--window", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause", type=Path, required=True)
    args = parser.parse_args()
    if args.pause.exists():
        raise RuntimeError("PAUSE marker present")
    control, parity = analyze(args.field, args.spectrum, args.gap, args.window, args.work, args.pause)
    result = {"format": "bressloff-translation-parity-v2",
              "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
              "implementation_status": "parity-aware conditional finite N15/M96 study",
              "public_claim_level": "conditional finite N15/M96 sampled-form diagnostic",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
              "stability_claim_allowed": False, "n": old.N, "m": old.M,
              "command": "python tools/bressloff_translation_parity.py --field Figure38-120/schur_spectrum/corrected-n15-5n.npy --spectrum reports/bressloff-schur-spectrum.json --gap reports/bressloff-schur-gap.json --window reports/bressloff-schur-window.json --work Figure38-123/translation_parity --out reports/bressloff-translation-parity.json --pause Figure38-123/PAUSE",
              "input": {"sha256": old.sha256(args.field), "path": "Figure38-120/schur_spectrum/corrected-n15-5n.npy",
                        "shape": list(np.load(args.field, mmap_mode="r").shape)},
              "method": "V=U-rW(d) with inversion parity diagnostics on U and H derivatives; odd cubic leakage is measured and retained; actual Gaussian fourth-derivative sup uses full chain; old and parity-aware formulas share identical fields and solves",
              "control": control, "parity": parity,
              "limits": ["No claim of rigorous rounding, continuum validity, or global stability.",
                         "The annulus and log-band controls are finite N15/M96 computations on the supplied field.",
                         "Parity leakage is measured and conservatively penalized; no exact parity or neutrality is assumed.",
                         "Direct endpoint and finite-difference checks are diagnostics, not a replacement for an interval proof."]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
