"""Independent N21/M96 translation-congruence annulus refinement."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.special import roots_legendre
from scipy.sparse.linalg import LinearOperator, cg, eigsh

from bressloff_angular_rate import BIAS, MU, Q
from bressloff_continuum import schedule
from bressloff_schur_spectrum import FourierOperator, high_bound

N, M = 21, 96
EIGEN_TOL = 1.0e-10
FLOATING_MARGIN = 5.0e-12
INERTIA_MARGIN = 1.0e-10
ANNULI = ((1.0e-4, 5.0e-4), (7.0e-5, 4.5e-4), (8.0e-5, 4.5e-4), (1.0e-4, 4.0e-4))
PRIOR_REPORTS = {
    "spectrum": "reports/bressloff-schur-refinement.json",
    "gap": "reports/bressloff-schur-gap.json",
    "window": "reports/bressloff-window-refinement.json",
}


# Pin the released evidence so the standalone archive also validates its inputs.
PRIOR_LF_SHA256 = {
    "spectrum": "872dc39255deb81859ab351994d2a0c24fedbcf16873b6ec0657bd1a2b09c42d",
    "gap": "dea2b0c1bee8b68d7fd754fa6ba78c4201c3d94fc45f85f2ddc93e63ec01707c",
    "window": "69bf1d3a5fa20f85f0900eb3424ff64bfbe9e3923b45b3013d8e9bd735692f2d",
}


def merge_intervals(intervals):
    ordered = sorted((float(a), float(b)) for a, b in intervals if a < b)
    merged = []
    for left, right in ordered:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return merged


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalized_sha256(path):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def validate_field(field):
    value = np.asarray(field)
    if value.shape != (N, N, M) or not np.isrealobj(value) or not np.isfinite(value).all():
        raise ValueError("expected finite real N21 M96 field")
    return value.astype(float, copy=False)


def geometric_intervals(lower, upper, count):
    if not (0 < lower < upper and int(count) == count and count > 0):
        raise ValueError("invalid geometric interval request")
    edges = np.geomspace(lower, upper, int(count) + 1)
    return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])]


def gaussian_third_scalar(t):
    t = np.asarray(t, dtype=float)
    return t * (3.0 - t * t) * np.exp(-0.5 * t * t)


def sharp_gaussian_maximum():
    candidates = np.array([0.0, math.sqrt(3.0 - math.sqrt(6.0)), math.sqrt(3.0 + math.sqrt(6.0))])
    return float(np.max(np.abs(gaussian_third_scalar(candidates))))


def third_directional_diagonal_bound():
    return float(0.1 * 2.0 * (Q * math.sqrt(1.5)) ** 3 * 28.0 * sharp_gaussian_maximum())


def wider_tail_tau(slope_upper):
    return float(0.4 * math.exp(-50.0) * MU * float(slope_upper) ** 2)


def annulus_lower_coefficient(a, b, a0_min, linear_norm, curvature_min, curvature_norm,
                             e0, e1, l1, l2, l3, w, g, tau=0.0):
    if not (0 < a <= b and g > 0 and all(np.isfinite(x) for x in
                                          (a0_min, linear_norm, curvature_min, curvature_norm,
                                           e0, e1, l1, l2, l3, w, g, tau))):
        raise ValueError("invalid annulus certificate inputs")
    v = float(np.sqrt(1.0 + (b * w) ** 2))
    complement = float(g - tau - b * l1 - 0.5 * b * b * l2 - b ** 3 * l3 / 6.0)
    e_over_r = float(e0 / a + e1 + b * (l1 * w + 0.5 * l2 * v) + b * b * l3 * v / 6.0 + tau * v / a)
    loss = float(b * (l1 * w * w + l2 * w + l3 * v * v / 6.0) +
                 0.5 * b * b * l2 * w * w + tau * v * v / a ** 2)
    if complement <= 0:
        schur = float("inf")
        coefficient = -float("inf")
    else:
        schur = e_over_r * e_over_r / complement
        coefficient = (min(0.0, a0_min) - FLOATING_MARGIN) / a ** 2 - linear_norm / a + curvature_min - loss - schur
    return {"a": float(a), "b": float(b), "v_b": v, "complement_lower": complement,
            "E_over_r_upper": e_over_r, "tail_tau": float(tau),
            "positive_relaxed_curvature": float(curvature_min), "curvature_norm": float(curvature_norm),
            "curvature_loss": loss, "schur_penalty_normalized": schur,
            "floating_margin": FLOATING_MARGIN, "normalized_lower_coefficient": coefficient,
            "implied_minimum": coefficient * a * a, "positive": bool(coefficient > 0.0)}


def evidence_certificate(spectrum_path, gap_path, window_path):
    supplied = {"spectrum": spectrum_path, "gap": gap_path, "window": window_path}
    for label, relative in PRIOR_REPORTS.items():
        if Path(supplied[label]).resolve() != Path(relative).resolve():
            raise ValueError(f"{label} must use {relative}")
        if normalized_sha256(supplied[label]) != PRIOR_LF_SHA256[label]:
            raise ValueError(f"{label} LF-normalized digest differs from the released evidence")
    spectrum = json.loads(Path(spectrum_path).read_text(encoding="utf-8"))
    gap = json.loads(Path(gap_path).read_text(encoding="utf-8"))
    window = json.loads(Path(window_path).read_text(encoding="utf-8"))
    zero = spectrum.get("sectors", {}).get("zero", {})
    values = np.asarray(zero.get("eigenvalues", []), dtype=float)
    if (values.size != 2 * N * N or not np.isfinite(values).all() or np.any(np.diff(values) < 0) or
            zero.get("shift") != [0.0, 0.0] or zero.get("n") != N or zero.get("m") != M or
            zero.get("nodes") != int(schedule(Q, N)["nodes"])):
        raise ValueError("N21 spectrum zero sector is not complete, shaped, ordered, or zero-shifted")
    row = next((item for item in gap.get("rows", []) if item.get("label") == "N21"), None)
    window_n = window.get("n") if window.get("n") is not None else window.get("control", {}).get("n")
    window_m = window.get("m") if window.get("m") is not None else window.get("control", {}).get("m")
    if row is None or row.get("n") != N or row.get("m") != M or window_n != N or window_m != M:
        raise ValueError("N21/M96 evidence dimensions do not agree")
    cert = window.get("control", {}).get("certificate", window.get("certificate", {}))
    if (window.get("format") != "bressloff-window-refinement-v1" or
            window.get("input", {}).get("shape") != [N, N, M] or
            cert.get("weyl_ordering") is not True):
        raise ValueError("N21 window certificate lacks Weyl ordering")
    field_hashes = [gap.get("fields", {}).get("N21", {}).get("sha256"), window.get("input", {}).get("sha256")]
    if any(not value for value in field_hashes) or field_hashes[0] != field_hashes[1]:
        raise ValueError("N21 spectrum and window field hashes are missing or disagree")
    if values.size >= 3:
        third = float(values[2] - zero.get("estimated_error", 0.0) - INERTIA_MARGIN)
        high = float(zero.get("complementary_block", {}).get("coercivity", row.get("high_coercivity_bound", {}).get("coercivity")))
        sigma = float(row.get("high_reconstruction", {}).get("coupling_sigma_upper", 0.0))
    else:
        third = float(values[2] - zero.get("estimated_error", 0.0) - INERTIA_MARGIN)
        high = float(row.get("high_coercivity_bound", {}).get("coercivity", 0.08))
        sigma = float(row.get("high_reconstruction", {}).get("coupling_sigma_upper", 0.1))
    lower = min(high, third) / (1.0 + sigma) ** 2 - FLOATING_MARGIN
    return {"spectrum_sha256": sha256(spectrum_path), "gap_sha256": sha256(gap_path),
            "window_sha256": sha256(window_path),
            "normalized_lf_sha256": {"spectrum": normalized_sha256(spectrum_path),
                                      "gap": normalized_sha256(gap_path), "window": normalized_sha256(window_path)},
            "zero_third_schur": third, "high_block_lower": high, "lift_norm_upper": sigma,
            "floating_margin": FLOATING_MARGIN, "full_complement_lower": lower,
            "weyl_ordering": True, "aperture_order": int(zero.get("nodes", row.get("aperture_nodes", 0))),
            "dimension": [N, N, M], "basis_defect": float(window.get("control", {}).get("ordinary_basis_residual", 0.0))}


def check_field_evidence(field_path, gap_path, window_path):
    field_digest = sha256(field_path)
    gap = json.loads(Path(gap_path).read_text(encoding="utf-8"))
    window = json.loads(Path(window_path).read_text(encoding="utf-8"))
    declared = []
    for label, item in gap.get("fields", {}).items():
        if label == "N21" and item.get("sha256"):
            declared.append(item["sha256"])
    declared.append(window.get("input", {}).get("sha256"))
    declared = [value for value in declared if value]
    if declared and any(value != field_digest for value in declared):
        raise ValueError("N21 evidence field hash does not match supplied field")
    return field_digest


def _geometry(n, m, shift):
    order = int(schedule(Q, n)["nodes"])
    nodes, weights = roots_legendre(order)
    phi = np.pi * (np.arange(m)[:, None] / m + nodes[None, :] / 3.0)
    co, si = np.cos(phi), np.sin(phi)
    ix = np.rint(np.fft.fftfreq(n) * n)
    x_index, y_index = np.meshgrid(ix, ix, indexing="ij")
    angle = 2.0 * np.pi / 3.0
    x = Q * (x_index + y_index * np.cos(angle) + shift[0] + shift[1] * np.cos(angle))
    y = Q * (y_index * np.sin(angle) + shift[1] * np.sin(angle))
    u = x[..., None, None] * co[None, None, :, :] + y[..., None, None] * si[None, None, :, :]
    du = np.stack((Q * co, Q * (np.cos(angle) * co + np.sin(angle) * si)), axis=0)
    return u, du, weights


def diagonal_derivatives(shift=(0.0, 0.0)):
    u, du, weights = _geometry(N, M, shift)
    e1, e9 = np.exp(-0.5 * u * u), np.exp(-4.5 * u * u)
    f1 = -u * e1 + 9.0 * u * e9
    f2 = (u * u - 1.0) * e1 + 9.0 * (1.0 - 9.0 * u * u) * e9
    weighted = weights[None, None, None, :]
    first = np.empty((2, N, N, M), dtype=float)
    second = np.empty((2, 2, N, N, M), dtype=float)
    for i in range(2):
        first[i] = 0.1 * np.sum(weighted * f1 * du[i][None, None, :, :], axis=3)
        for j in range(2):
            second[i, j] = 0.1 * np.sum(weighted * f2 * du[i][None, None, :, :] * du[j][None, None, :, :], axis=3)
    return first.reshape(2, N * N, M).transpose(1, 2, 0), second.transpose(2, 3, 4, 0, 1).reshape(N * N, M, 2, 2)


def _project(basis, value):
    return value - basis @ (basis.T @ value)


def _h_derivative(operator, diagonal, vector):
    value = vector.reshape(operator.size, operator.m)
    return (-MU * operator.S(operator.S(value) * diagonal)).ravel()


def _circle(a, b, c, grid_count=65536):
    angles = 2.0 * np.pi * np.arange(grid_count) / grid_count
    blocks = a[None] + np.cos(angles)[:, None, None] * b + np.sin(angles)[:, None, None] * c
    eigs = np.linalg.eigvalsh((blocks + blocks.transpose(0, 2, 1)) / 2.0)
    k = int(np.argmin(eigs[:, 0]))
    loss = np.pi / grid_count * float(np.hypot(np.linalg.norm(b, 2), np.linalg.norm(c, 2)))
    return {"grid_count": grid_count, "sampled_min": float(eigs[k, 0]), "enclosed_lower": float(eigs[k, 0] - loss),
            "angular_lipschitz_loss": loss, "weak_doubled_angle": float(angles[k]),
            "spectral_norm_B": float(np.linalg.norm(b, 2)), "spectral_norm_C": float(np.linalg.norm(c, 2))}


def analyze(field, evidence, work, pause):
    if pause.exists():
        raise RuntimeError("PAUSE marker present")
    op = FourierOperator(validate_field(field), (0.0, 0.0))
    size = op.size * op.m
    seed = np.linspace(1.0, 2.0, size); seed /= np.linalg.norm(seed)
    lop = LinearOperator((size, size), matvec=lambda x: op.H(x.reshape(op.size, op.m)).ravel(), dtype=float)
    vals, vecs = eigsh(lop, k=4, which="SA", v0=seed, ncv=48, tol=EIGEN_TOL, maxiter=1200)
    order = np.argsort(vals); vals, basis = vals[order], vecs[:, order[:2]]
    h0 = np.column_stack([op.H(basis[:, k].reshape(op.size, op.m)).ravel() for k in range(2)])
    a0 = basis.T @ h0
    first_diag, second_diag = diagonal_derivatives()
    first = np.empty((2, size, 2))
    for i in range(2):
        for j in range(2): first[i, :, j] = _h_derivative(op, first_diag[:, :, i], basis[:, j])
    def comp(x):
        z = _project(basis, x)
        return _project(basis, op.H(z.reshape(op.size, op.m)).ravel())
    clop = LinearOperator((size, size), matvec=comp, dtype=float)
    solved = np.empty((2, size, 2)); residuals = []
    for i in range(2):
        for j in range(2):
            rhs = _project(basis, first[i, :, j]); sol, info = cg(clop, rhs, rtol=1e-10, atol=0.0, maxiter=800)
            if info: raise ArithmeticError(f"complement solve failed ({i},{j}): {info}")
            solved[i, :, j] = sol; residuals.append(float(np.linalg.norm(comp(sol) - rhs) / max(np.linalg.norm(rhs), 1e-300)))
    W = np.asarray([_project(basis, solved[i]) for i in range(2)])
    hw = np.asarray([np.column_stack([op.H(W[i][:, k].reshape(op.size, op.m)).ravel() for k in range(2)]) for i in range(2)])
    e0 = float(np.linalg.norm(_project(basis, h0), 2))
    e1 = float(np.sqrt(sum(np.linalg.norm(_project(basis, first[i] - hw[i]), 2) ** 2 for i in range(2))))
    linear = np.asarray([basis.T @ first[i] - W[i].T @ h0 - h0.T @ W[i] for i in range(2)])
    K = np.empty((2, 2, 2, 2))
    for i in range(2):
        for j in range(2):
            direct = basis.T @ np.column_stack([_h_derivative(op, second_diag[:, :, i, j], basis[:, k]) for k in range(2)])
            K[i, j] = 0.5 * direct - W[i].T @ first[j] - first[j].T @ W[i] + W[i].T @ hw[j]
    A = 0.5 * (K[0, 0] + K[1, 1]); B = 0.5 * (K[0, 0] - K[1, 1]); C = 0.5 * (K[0, 1] + K[1, 0])
    angular = _circle(A, B, C); curvature_norm = float(np.hypot(np.linalg.norm(B, 2), np.linalg.norm(C, 2)))
    linear_norm = float(np.sqrt(sum(np.linalg.norm(x, 2) ** 2 for x in linear)))
    h = MU * op.upper ** 2; l1 = float(h * np.max(np.linalg.norm(first_diag, axis=-1)))
    l2 = float(h * np.max(np.linalg.norm(second_diag, axis=(-2, -1)))); l3 = float(h * third_directional_diagonal_bound())
    high_live = high_bound(op); initial_weyl = evidence["full_complement_lower"] - e0
    projected_min = float(np.linalg.eigvalsh((a0 + a0.T) / 2.0)[0])
    if not float(np.linalg.eigvalsh((a0 + a0.T) / 2.0)[-1]) < initial_weyl: raise ArithmeticError("Weyl ordering failed")
    tau = wider_tail_tau(high_live["slope_range"][1]); w = float(np.sqrt(sum(np.linalg.norm(W[i], 2) ** 2 for i in range(2))))
    work.mkdir(parents=True, exist_ok=True); status = work / "status.txt"
    status.write_text(f"running; pid={os.getpid()}; iterations=1; results=zero basis and derivatives\n", encoding="utf-8")
    direct = []; weak = angular["weak_doubled_angle"] / 2.0
    directions = np.unique(np.mod([0.0, np.pi / 2.0, weak, weak + np.pi / 2.0], 2.0 * np.pi))
    for index, angle in enumerate(directions):
        if pause.exists(): raise RuntimeError("PAUSE marker present")
        row = {"angle": float(angle), "checks": []}; direction = np.array([np.cos(angle), np.sin(angle)])
        for radius in (ANNULI[0][0], ANNULI[0][1]):
            shifted = FourierOperator(field, tuple(radius * direction)); s = shifted.size * shifted.m
            slop = LinearOperator((s, s), matvec=lambda x, q=shifted: q.H(x.reshape(q.size, q.m)).ravel(), dtype=float)
            actual, vectors = eigsh(slop, k=4, which="SA", v0=basis[:, 0], ncv=48, tol=EIGEN_TOL, maxiter=1200)
            residual = [float(np.linalg.norm(slop @ vectors[:, j] - actual[j] * vectors[:, j])) for j in range(4)]
            row["checks"].append({"radius": radius, "eigenvalues_first_four": actual.tolist(), "eigsh_residuals": residual, "max_eigsh_residual": max(residual)})
        direct.append(row); status.write_text(f"running; pid={os.getpid()}; iterations={index + 2}; results=direction {index + 1}/{len(directions)}\n", encoding="utf-8")
    rows = []
    for a, b in ANNULI:
        cert = annulus_lower_coefficient(a, b, projected_min, linear_norm, angular["enclosed_lower"], curvature_norm, e0, e1, l1, l2, l3, w, initial_weyl, tau)
        cert["angular_enclosure"] = angular; rows.append(cert)
    grid_rows = []
    for a, b in geometric_intervals(7.0e-5, 5.0e-4, 8):
        cert = annulus_lower_coefficient(a, b, projected_min, linear_norm, angular["enclosed_lower"], curvature_norm, e0, e1, l1, l2, l3, w, initial_weyl, tau)
        grid_rows.append(cert)
    positives = [x for x in grid_rows if x["positive"]]
    connected = merge_intervals((x["a"], x["b"]) for x in positives)
    isolated = [interval for interval in connected if sum(x["a"] >= interval[0] and x["b"] <= interval[1] for x in positives) == 1]
    status.write_text(f"finished; pid={os.getpid()}; iterations={len(directions) + 2}; results=verified N21 conditional annulus\n", encoding="utf-8")
    return {"ordinary_eigenvalues_first_four": vals.tolist(), "ordinary_low_projected_block": a0.tolist(), "basis_defect": e0,
            "basis_orthonormality_error": float(np.linalg.norm(basis.T @ basis - np.eye(2), 2)), "projected_low_block_min": projected_min,
            "weyl_ordering_satisfied": True, "initial_weyl_rhs": initial_weyl, "full_native_angular_chain_factor": float((Q * math.sqrt(1.5)) ** 3),
            "wider_cutoff_tail_tau": tau, "complement_solve_max_relative_residual": max(residuals),
            "sharp_gaussian_maximum": sharp_gaussian_maximum(), "multiplier_bounds": {"h": h, "l1": l1, "l2": l2, "l3": l3},
            "annulus_rows": rows, "geometric_grid_rows": grid_rows,
            "direct_endpoint_checks": direct, "evidence": evidence, "aperture_order": int(op.order),
            "conditional_positive_radii": {"status": "positive conditional annulus" if positives else "obstructed",
                "connected_union": connected, "isolated_components": isolated,
                "qualifying_union": [connected[0][0], connected[-1][1]] if len(connected) == 1 else connected,
                "qualifying_ranges": [[x["a"], x["b"]] for x in positives]}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", type=Path, required=True); parser.add_argument("--spectrum", type=Path, required=True)
    parser.add_argument("--gap", type=Path, required=True); parser.add_argument("--window", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True); parser.add_argument("--out", type=Path, required=True); parser.add_argument("--pause", type=Path, required=True)
    args = parser.parse_args()
    if args.pause.exists(): raise RuntimeError("PAUSE marker present")
    field = validate_field(np.load(args.field, allow_pickle=False)); check_field_evidence(args.field, args.gap, args.window)
    evidence = evidence_certificate(args.spectrum, args.gap, args.window)
    result = {"format": "bressloff-translation-refinement-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
              "implementation_status": "independent N21/M96 translation-congruence annulus refinement", "public_claim_level": "conditional finite sampled sign; no stability claim",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False,
              "n": N, "m": M, "q": Q, "mu": MU, "bias": BIAS, "input": {"path": "Figure38-120/schur_refinement/corrected-n21-5n.npy", "shape": list(field.shape), "sha256": sha256(args.field)},
              "evidence_paths": PRIOR_REPORTS,
              "method": "independent ordinary H low plane, actual complementary CG solves, full native angular chain derivative bounds, sharp Gaussian envelope, zero-Schur min(high,third-error)/(1+sigma)^2 minus 5e-12, Weyl ordering, finite geometric annulus grid and endpoint eigsh checks; no exact neutrality assumption",
              "control": analyze(field, evidence, args.work, args.pause),
              "limits": ["Finite N21/M96 sampled-form sign only; no exact neutrality, continuum, global, calibration, or stability claim.", "The annulus certificate is rigorous-in-form for supplied finite inputs, not interval arithmetic.", "Only four independent directions and the two primary endpoints are directly eigsh-checked; the angular/radial bounds cover the stated annulus conditionally."],
              "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_translation_refinement.py --field Figure38-120/schur_refinement/corrected-n21-5n.npy --spectrum reports/bressloff-schur-refinement.json --gap reports/bressloff-schur-gap.json --window reports/bressloff-window-refinement.json --work Figure38-122/translation_refinement --out reports/bressloff-translation-refinement.json --pause Figure38-122/PAUSE"}
    n15 = json.loads(Path("reports/bressloff-translation-window.json").read_text(encoding="utf-8"))
    positive = result["control"]["conditional_positive_radii"]["qualifying_ranges"]
    n15_ranges = n15.get("control", {}).get("conditional_positive_radii", {}).get("qualifying_ranges", [])
    result["comparison"] = {"n15_positive_ranges": n15_ranges, "positive_intersection": merge_intervals((max(a, c), min(b, d)) for a, b in positive for c, d in n15_ranges if max(a, c) < min(b, d)) if positive else [], "status": "reported only because N21 certificate is positive" if positive else "N21 obstructed; no intersection reported"}
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__": main()
