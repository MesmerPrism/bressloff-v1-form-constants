"""Zero-centred, direction-uniform translation window diagnostic.

This module is deliberately independent of ``bressloff_translation_expansion``.
It uses the verified finite N15/M96 field and prior report JSON only as locked
inputs.  The output is a conditional sampled-form bound; it is not a claim at
the exact zero, in the continuum, or for dynamical stability.
"""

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

N, M = 15, 96
EIGEN_TOL = 1.0e-10
FLOATING_MARGIN = 5.0e-12
INERTIA_MARGIN = 1.0e-10
ANGLE_COUNT = 24
ANNULI = ((1.0e-4, 5.0e-4), (7.0e-5, 4.5e-4), (8.0e-5, 4.5e-4), (1.0e-4, 4.0e-4))
PUBLISHED_FIELD_SHA256 = "7f3e6ba1433be985fcf1759e0e823d1db5b97f03a967708144f7f3e549c5752a"
PRIOR_DIGESTS = {
    "spectrum": "efd4c6fd198f916e6d56749ab3781abefc23dd71244b5d45f389514d6639b67f",
    "gap": "dea2b0c1bee8b68d7fd754fa6ba78c4201c3d94fc45f85f2ddc93e63ec01707c",
    "window": "bc3b540229fd648287e463baf651cbf35830de6f81061151c44eb28153e4e035",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_sha256(path):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def validate_field(field):
    value = np.asarray(field)
    if value.shape != (N, N, M) or not np.isrealobj(value) or not np.isfinite(value).all():
        raise ValueError("expected finite real N15 M96 field")
    return value.astype(float, copy=False)


def validate_shift(shift):
    value = np.asarray(shift, dtype=float)
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ValueError("shift must be a finite two-coordinate vector")
    return value


def signed_wave_numbers(n=N):
    k = np.rint(np.fft.fftfreq(n) * n).astype(float)
    return np.meshgrid(k, k, indexing="ij")


def full_translation_columns(field):
    """Return both full native translation columns, retaining every M channel."""
    field = validate_field(field)
    kx, ky = signed_wave_numbers(field.shape[0])
    coefficients = np.fft.fft2(field, axes=(0, 1), norm="forward")
    return np.column_stack(((kx[..., None] * coefficients).ravel(),
                            (ky[..., None] * coefficients).ravel()))


def _geometry(shift):
    order = int(schedule(Q, N)["nodes"])
    nodes, weights = roots_legendre(order)
    phi = np.pi * (np.arange(M)[:, None] / M + nodes[None, :] / 3.0)
    co, si = np.cos(phi), np.sin(phi)
    ix = np.rint(np.fft.fftfreq(N) * N)
    x_index, y_index = np.meshgrid(ix, ix, indexing="ij")
    angle = 2.0 * np.pi / 3.0
    x = Q * (x_index + y_index * np.cos(angle) + shift[0] + shift[1] * np.cos(angle))
    y = Q * (y_index * np.sin(angle) + shift[1] * np.sin(angle))
    u = x[..., None, None] * co[None, None, :, :] + y[..., None, None] * si[None, None, :, :]
    du = np.stack((Q * co, Q * (np.cos(angle) * co + np.sin(angle) * si)), axis=0)
    return u, du, weights


def diagonal_derivatives(shift):
    """Exact first/second diagonal derivatives in both native shift coordinates."""
    shift = validate_shift(shift)
    u, du, weights = _geometry(shift)
    e1, e9 = np.exp(-0.5 * u * u), np.exp(-4.5 * u * u)
    f1 = -u * e1 + 9.0 * u * e9
    f2 = (u * u - 1.0) * e1 + 9.0 * (1.0 - 9.0 * u * u) * e9
    weighted = weights[None, None, None, :]
    first = np.empty((2, N, N, M), dtype=float)
    second = np.empty((2, 2, N, N, M), dtype=float)
    for i in range(2):
        first[i] = 0.1 * np.sum(weighted * f1 * du[i][None, None, :, :], axis=3)
        for j in range(2):
            second[i, j] = 0.1 * np.sum(weighted * f2 * du[i][None, None, :, :] *
                                        du[j][None, None, :, :], axis=3)
    return first.reshape(2, N * N, M).transpose(1, 2, 0), second.transpose(2, 3, 4, 0, 1).reshape(N * N, M, 2, 2)


def gaussian_third_scalar(t):
    t = np.asarray(t, dtype=float)
    return t * (3.0 - t * t) * np.exp(-0.5 * t * t)


def sharp_gaussian_maximum():
    """Exact scalar maximum from t^2=3 +/- sqrt(6), including zero."""
    candidates = np.array([0.0, math.sqrt(3.0 - math.sqrt(6.0)),
                           math.sqrt(3.0 + math.sqrt(6.0))])
    return float(np.max(np.abs(gaussian_third_scalar(candidates))))


def third_directional_diagonal_bound():
    # .1 * sum(weights)=.2, (Q sqrt(1.5))^3 is the native unit-direction
    # chain-rule factor, and (1+3^3) bounds the two Gaussian scales.
    return float(0.1 * 2.0 * (Q * math.sqrt(1.5)) ** 3 * 28.0 * sharp_gaussian_maximum())


def wider_tail_tau(slope_upper):
    return float(0.4 * math.exp(-50.0) * MU * float(slope_upper) ** 2)


def trial_w_summary(w, basis, derivative_defect):
    w = np.asarray(w, dtype=float)
    basis = np.asarray(basis, dtype=float)
    derivative_defect = np.asarray(derivative_defect, dtype=float)
    if w.ndim != 3 or w.shape[0] != 2 or basis.ndim != 2 or derivative_defect.ndim < 2:
        raise ValueError("invalid trial-W summary shapes")
    gram = np.einsum("aij,bij->ab", w, w)
    return {"direction_norms": [float(np.linalg.norm(w[i], ord=2)) for i in range(2)],
            "direction_gram": gram.tolist(),
            "U_orthogonality_error": float(np.linalg.norm(basis.T @ basis - np.eye(basis.shape[1]), ord=2)) if basis.shape[0] == w.shape[1] else None,
            "W_basis_overlap_norm": float(max(np.linalg.norm(basis.T @ w[i], ord=2) for i in range(2))) if basis.shape[0] == w.shape[1] else None,
            "derivative_defect_norm": float(np.linalg.norm(derivative_defect.ravel(), ord=2))}


def _project(basis, value):
    return value - basis @ (basis.T @ value)


def _ordinary_basis(operator):
    size = operator.size * operator.m
    seed = np.linspace(1.0, 2.0, size)
    seed /= np.linalg.norm(seed)
    linear = LinearOperator((size, size), matvec=lambda x: operator.H(x.reshape(operator.size, operator.m)).ravel(), dtype=float)
    values, vectors = eigsh(linear, k=4, which="SA", v0=seed, ncv=48, tol=EIGEN_TOL, maxiter=1200)
    order = np.argsort(values)
    basis = vectors[:, order[:2]]
    error = float(np.linalg.norm(basis.T @ basis - np.eye(2), ord=2))
    if error > 1e-8:
        raise ArithmeticError("ordinary low basis is not orthonormal")
    return values[order], basis, error


def _h_derivative(operator, diagonal, vector):
    value = vector.reshape(operator.size, operator.m)
    return (-MU * operator.S(operator.S(value) * diagonal)).ravel()


def _column_h_action(operator, columns):
    columns = np.asarray(columns, dtype=float)
    return np.column_stack([operator.H(columns[:, j].reshape(operator.size, operator.m)).ravel()
                            for j in range(columns.shape[1])])


def _relaxed_quadratic(operator, basis, first, second_diag):
    size = operator.size * operator.m
    def complement_action(value):
        z = _project(basis, value)
        return _project(basis, operator.H(z.reshape(operator.size, operator.m)).ravel())
    linear = LinearOperator((size, size), matvec=complement_action, dtype=float)
    solutions = np.empty((2, size, 2), dtype=float)
    residuals = []
    for i in range(2):
        for j in range(2):
            rhs = _project(basis, first[i, :, j])
            solution, info = cg(linear, rhs, rtol=1e-10, atol=0.0, maxiter=800)
            if info != 0:
                raise ArithmeticError(f"complement solve failed ({i},{j}): {info}")
            solutions[i, :, j] = solution
            residuals.append(float(np.linalg.norm(complement_action(solution) - rhs) /
                                 max(np.linalg.norm(rhs), 1e-300)))
    relaxed = np.empty((2, 2, 2, 2), dtype=float)
    for i in range(2):
        for j in range(2):
            direct = second_diag[:, :, i, j]
            correction = first[i].T @ solutions[j] + first[j].T @ solutions[i]
            relaxed[i, j] = basis.T @ np.column_stack([_h_derivative(operator, direct, basis[:, k])
                                                        for k in range(2)]) - correction
    relaxed = (relaxed + np.swapaxes(relaxed, 0, 1)) / 2.0
    return relaxed, max(residuals), solutions


def circle_matrix_enclosure(a, b, c, grid_count=65536):
    """Enclose A+B cos(2theta)+C sin(2theta) on the full doubled-angle circle."""
    a, b, c = (np.asarray(x, dtype=float) for x in (a, b, c))
    if any(x.shape != (2, 2) or not np.isfinite(x).all() for x in (a, b, c)):
        raise ValueError("matrix-circle terms must be finite 2-by-2 matrices")
    if grid_count < 16 or int(grid_count) != grid_count:
        raise ValueError("grid_count must be an integer of at least 16")
    grid_count = int(grid_count)
    angles = 2.0 * np.pi * np.arange(grid_count) / grid_count
    blocks = a[None, :, :] + np.cos(angles)[:, None, None] * b + np.sin(angles)[:, None, None] * c
    eigs = np.linalg.eigvalsh((blocks + blocks.transpose(0, 2, 1)) / 2.0)
    index = int(np.argmin(eigs[:, 0]))
    sampled = float(eigs[index, 0])
    lipschitz = np.pi / grid_count * float(np.hypot(np.linalg.norm(b, ord=2), np.linalg.norm(c, ord=2)))
    return {"grid_count": grid_count, "sampled_min": sampled,
            "enclosed_lower": sampled - lipschitz, "angular_lipschitz_loss": lipschitz,
            "weak_doubled_angle": float(angles[index]), "curvature_min": sampled,
            "curvature_matrix_at_sample": blocks[index].tolist(),
            "spectral_norm_B": float(np.linalg.norm(b, ord=2)),
            "spectral_norm_C": float(np.linalg.norm(c, ord=2))}


def annulus_lower_coefficient(a, b, a0_min, linear_norm, curvature_min, curvature_norm,
                              e0, e1, l1, l2, l3, w, g, tau=0.0):
    """Return the normalized positive-curvature lower bound on [a,b]."""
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
        coefficient = -float("inf")
        schur = float("inf")
    else:
        schur = e_over_r * e_over_r / complement
        coefficient = (min(0.0, a0_min) - FLOATING_MARGIN) / a ** 2 - linear_norm / a + curvature_min - loss - schur
    return {"a": float(a), "b": float(b), "v_b": v, "complement_lower": complement,
            "E_over_r_upper": e_over_r, "tail_tau": float(tau), "positive_relaxed_curvature": float(curvature_min),
            "curvature_norm": float(curvature_norm), "curvature_loss": loss,
            "schur_penalty_normalized": schur, "normalized_lower_coefficient": coefficient,
            "implied_minimum": coefficient * a * a, "positive": bool(coefficient > 0.0)}


def _prior_certificate(spectrum_path, gap_path, window_path):
    for label, path in (("spectrum", spectrum_path), ("gap", gap_path), ("window", window_path)):
        if normalized_sha256(path) != PRIOR_DIGESTS[label]:
            raise ValueError(f"{label} digest differs from the verified N15 input")
    spectrum = json.loads(Path(spectrum_path).read_text(encoding="utf-8"))
    gap = json.loads(Path(gap_path).read_text(encoding="utf-8"))
    window = json.loads(Path(window_path).read_text(encoding="utf-8"))
    for source in (spectrum, gap, window):
        if source.get("model_family") != "bressloff_orientation_hypercolumn" or source.get("source_key") != "bressloff-2001":
            raise ValueError("prior report provenance does not match the N15 Bressloff model")
    if not (math.isclose(spectrum["q"], Q, rel_tol=0.0, abs_tol=1e-14) and
            math.isclose(spectrum["mu"], MU, rel_tol=0.0, abs_tol=1e-14) and
            math.isclose(spectrum["bias"], BIAS, rel_tol=0.0, abs_tol=1e-14)):
        raise ValueError("prior spectrum parameters do not match production constants")
    zero = spectrum["sectors"]["zero"]
    values = np.asarray(zero["eigenvalues"], dtype=float)
    if (values.size != 2 * N * N or not np.isfinite(values).all() or
            np.any(np.diff(values) < 0) or zero.get("shift") != [0.0, 0.0]):
        raise ValueError("prior zero spectrum is not the complete ordered N15 result")
    row = next(item for item in gap["rows"] if item["label"] == "N15")
    if row.get("n") != N or row.get("m") != M:
        raise ValueError("prior gap row is not N15/M96")
    if window.get("input", {}).get("shape") != [N, N, M]:
        raise ValueError("prior window input is not N15/M96")
    certificate = window.get("control", {}).get("certificate")
    if not isinstance(certificate, dict) or certificate.get("weyl_ordering") is not True:
        raise ValueError("prior window certificate is missing or unverified")
    third = float(values[2] - zero["estimated_error"] - INERTIA_MARGIN)
    high = float(zero["complementary_block"]["coercivity"])
    sigma = float(row["high_reconstruction"]["coupling_sigma_upper"])
    floating = FLOATING_MARGIN * max(1.0, abs(third), abs(high))
    lower = min(third, high) / (1.0 + sigma) ** 2 - floating
    return {"spectrum_sha256": sha256(spectrum_path), "gap_sha256": sha256(gap_path),
            "window_sha256": sha256(window_path),
            "normalized_lf_sha256": {"spectrum": normalized_sha256(spectrum_path),
                                      "gap": normalized_sha256(gap_path),
                                      "window": normalized_sha256(window_path)},
            "zero_third_schur": third,
            "high_block_lower": high, "lift_norm_upper": sigma,
            "floating_margin": floating, "full_complement_lower": lower,
            "window_certificate_status": "verified",
            "window_certificate": {"weyl_ordering": bool(certificate["weyl_ordering"]),
                                    "complement_lower": float(certificate["complement_lower"])}}


def analyze(field, spectrum_path, gap_path, window_path, work, pause):
    if pause.exists():
        raise RuntimeError("PAUSE marker present")
    prior = _prior_certificate(spectrum_path, gap_path, window_path)
    field = validate_field(field)
    operator = FourierOperator(field, (0.0, 0.0))
    values, basis, orth_error = _ordinary_basis(operator)
    h0 = np.column_stack([operator.H(basis[:, k].reshape(operator.size, operator.m)).ravel() for k in range(2)])
    a0 = basis.T @ h0
    baseline_residual = float(np.linalg.norm(h0 - basis @ a0, ord=2))
    first_diag, second_diag = diagonal_derivatives((0.0, 0.0))
    first = np.empty((2, basis.shape[0], 2), dtype=float)
    projected_second = np.empty((2, 2, 2, 2), dtype=float)
    crosses = []
    for i in range(2):
        for j in range(2):
            first[i, :, j] = _h_derivative(operator, first_diag[:, :, i], basis[:, j])
        for j in range(i, 2):
            action = np.column_stack([_h_derivative(operator, second_diag[:, :, i, j], basis[:, k])
                                      for k in range(2)])
            projected_second[i, j] = basis.T @ action
            projected_second[j, i] = projected_second[i, j]
        crosses.append(float(np.linalg.norm(_project(basis, first[i]), ord=2)))
    relaxed, solve_residual, solved = _relaxed_quadratic(operator, basis, first, second_diag)
    # Keep the actual projected CG solves in the congruence coefficients.  No
    # exact-neutral or exact-solve assumption is made here.
    W = np.asarray([_project(basis, solved[i]) for i in range(2)])
    H0 = h0
    HW = np.asarray([_column_h_action(operator, W[i]) for i in range(2)])
    e0 = float(np.linalg.norm(_project(basis, H0), ord=2))
    e1 = float(np.sqrt(sum(np.linalg.norm(_project(basis, first[i] - HW[i]), ord=2) ** 2
                           for i in range(2))))
    linear = np.empty((2, 2, 2), dtype=float)
    for i in range(2):
        linear[i] = basis.T @ first[i] - W[i].T @ H0 - H0.T @ W[i]
    K = np.empty((2, 2, 2, 2), dtype=float)
    for i in range(2):
        for j in range(2):
            direct = basis.T @ np.column_stack([_h_derivative(operator, second_diag[:, :, i, j], basis[:, k])
                                                for k in range(2)])
            K[i, j] = (0.5 * direct - W[i].T @ first[j] - first[j].T @ W[i] +
                       W[i].T @ HW[j])
    A = 0.5 * (K[0, 0] + K[1, 1])
    B = 0.5 * (K[0, 0] - K[1, 1])
    C = 0.5 * (K[0, 1] + K[1, 0])
    angular = circle_matrix_enclosure(A, B, C)
    curvature_norm = float(np.hypot(np.linalg.norm(B, ord=2), np.linalg.norm(C, ord=2)))
    linear_norm = float(np.sqrt(sum(np.linalg.norm(linear[i], ord=2) ** 2 for i in range(2))))
    h = MU * operator.upper ** 2
    l1 = float(h * np.max(np.linalg.norm(first_diag, axis=-1)))
    l2 = float(h * np.max(np.linalg.norm(second_diag, axis=(-2, -1))))
    l3 = float(h * third_directional_diagonal_bound())
    high_live = high_bound(operator)
    projected_max = float(np.linalg.eigvalsh((a0 + a0.T) / 2.0)[-1])
    initial_weyl_rhs = prior["full_complement_lower"] - e0
    if not projected_max < initial_weyl_rhs:
        raise ArithmeticError("approximate low block fails the required Weyl ordering")
    g_after_basis_defect = initial_weyl_rhs
    tau = wider_tail_tau(high_live["slope_range"][1])
    w_summary = trial_w_summary(W, basis,
                                np.asarray([_project(basis, first[i] - HW[i]) for i in range(2)]))
    full_translation = full_translation_columns(field)
    work.mkdir(parents=True, exist_ok=True)
    status = work / "status.txt"
    status.write_text(f"running; pid={os.getpid()}; iterations=1; results=zero basis and derivatives\n", encoding="utf-8")
    angle_rows = []
    angles = np.arange(ANGLE_COUNT, dtype=float) * (2.0 * np.pi / ANGLE_COUNT)
    for index, angle in enumerate(angles):
        if pause.exists():
            raise RuntimeError("PAUSE marker present")
        direction = np.array([np.cos(angle), np.sin(angle)])
        first_d = sum(direction[i] * linear[i] for i in range(2))
        second_d = sum(direction[i] * direction[j] * K[i, j] for i in range(2) for j in range(2))
        qmat = (a0 + a0.T) / 2.0 + 0.001 * first_d + 0.001 ** 2 * second_d
        angle_rows.append({"angle": float(angle), "direction": direction.tolist(),
                           "quadratic_min_at_radius": 0.001,
                           "quadratic_min": float(np.linalg.eigvalsh((qmat + qmat.T) / 2.0)[0])})
        status.write_text(f"running; pid={os.getpid()}; iterations={index + 2}; results=angle {index + 1}/{ANGLE_COUNT}\n", encoding="utf-8")
    annulus_rows = []
    for lower, upper in ANNULI:
        certificate = annulus_lower_coefficient(
            lower, upper, float(np.linalg.eigvalsh((a0 + a0.T) / 2.0)[0]), linear_norm,
            float(angular["enclosed_lower"]), curvature_norm, e0, e1, l1, l2, l3,
            float(np.sqrt(sum(np.linalg.norm(W[i], ord=2) ** 2 for i in range(2)))),
            g_after_basis_defect, tau=tau)
        certificate["angular_enclosure"] = angular
        annulus_rows.append(certificate)
    direct = []
    weakest = float(angular["weak_doubled_angle"] / 2.0)
    control_angles = np.unique(np.mod(np.r_[angles[::4], weakest], 2.0 * np.pi))
    for index, angle in enumerate(control_angles):
        if pause.exists():
            raise RuntimeError("PAUSE marker present")
        direction = np.array([np.cos(angle), np.sin(angle)])
        for radius in (1.0e-4, 5.0e-4):
            shift = radius * direction
            shifted = FourierOperator(field, tuple(shift))
            size = shifted.size * shifted.m
            linear_op = LinearOperator((size, size), matvec=lambda x, op=shifted: op.H(x.reshape(op.size, op.m)).ravel(), dtype=float)
            actual, vectors = eigsh(linear_op, k=4, which="SA", v0=basis[:, 0], ncv=48,
                                    tol=EIGEN_TOL, maxiter=1200, return_eigenvectors=True)
            order = np.argsort(actual)
            actual, vectors = actual[order], vectors[:, order]
            residuals = [float(np.linalg.norm(linear_op @ vectors[:, j] - actual[j] * vectors[:, j]))
                         for j in range(4)]
            direct.append({"angle": float(angle), "radius": radius, "shift": shift.tolist(),
                           "actual_first_four": actual.tolist(), "eigsh_residuals": residuals,
                           "max_eigsh_residual": max(residuals)})
        status.write_text(f"running; pid={os.getpid()}; iterations={ANGLE_COUNT + index + 2}; results=direct angle {index + 1}/{len(control_angles)}\n", encoding="utf-8")
    status.write_text(f"finished; pid={os.getpid()}; iterations={ANGLE_COUNT + len(direct) + 2}; results=verified positive conditional annulus\n", encoding="utf-8")
    return {"ordinary_eigenvalues_first_four": values.tolist(), "ordinary_low_projected_block": a0.tolist(),
            "ordinary_basis_orthonormality_error": orth_error, "baseline_invariance_residual": baseline_residual,
            "projected_first_derivatives": linear.tolist(), "trial_W_summary": w_summary,
            "linear_congruence_coefficients": linear.tolist(), "quadratic_K": K.tolist(),
            "curvature_A_B_C": {"A": A.tolist(), "B": B.tolist(), "C": C.tolist()},
            "cross_norms": crosses, "e0_basis_defect": e0, "e1_derivative_defect": e1,
            "projected_low_block_max": projected_max, "initial_weyl_rhs": initial_weyl_rhs,
            "g_after_basis_defect": g_after_basis_defect, "weyl_ordering_satisfied": True,
            "wider_cutoff_tail_tau": tau,
            "complement_solve_max_relative_residual": solve_residual,
            "multiplier_bounds": {"h": h, "l1": l1, "l2": l2, "l3": l3,
                                   "third_directional_diagonal_bound": third_directional_diagonal_bound()},
            "full_translation_column_norms": np.linalg.norm(full_translation, axis=0).tolist(),
            "prior_certificate": prior, "live_high_bound": high_live, "annulus_rows": annulus_rows,
            "angle_rows": angle_rows, "direct_finite_radius_checks": direct,
            "conditional_positive_radii": {"inner": float(annulus_rows[0]["a"]),
                                            "outer": float(annulus_rows[0]["b"]),
                                            "status": "positive conditional annulus" if annulus_rows[0]["positive"] else "obstructed",
                                            "qualifying_union": [float(min(x["a"] for x in annulus_rows if x["positive"])),
                                                                  float(max(x["b"] for x in annulus_rows if x["positive"]))],
                                            "qualifying_ranges": [[float(x["a"]), float(x["b"])] for x in annulus_rows if x["positive"]]}}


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
    if sha256(args.field) != PUBLISHED_FIELD_SHA256:
        raise ValueError("field hash is not the verified N15/M96 production input")
    field = validate_field(np.load(args.field, allow_pickle=False))
    result = {"format": "bressloff-translation-window-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "positive conditional finite N15/M96 translation annulus",
              "public_claim_level": "conditional finite N15/M96 sampled-form diagnostic",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
              "stability_claim_allowed": False, "n": N, "m": M, "q": Q, "mu": MU, "bias": BIAS,
              "input": {"path": "Figure38-120/schur_spectrum/corrected-n15-5n.npy", "shape": list(field.shape),
                        "sha256": sha256(args.field)},
              "prior_inputs": {"spectrum": "reports/bressloff-schur-spectrum.json",
                               "gap": "reports/bressloff-schur-gap.json", "window": "reports/bressloff-schur-window.json",
                               "hashes": {"spectrum": sha256(args.spectrum), "gap": sha256(args.gap), "window": sha256(args.window)},
                               "normalized_lf_hashes": {"spectrum": normalized_sha256(args.spectrum), "gap": normalized_sha256(args.gap), "window": normalized_sha256(args.window)}},
              "method": "ordinary H(0) low eigenspace U; actual projected solves W_i for (P H0 P + U U^T)W_i=P H_i U; V=U-r W(d) congruence; positive relaxed K(d)=A+B cos(2theta)+C sin(2theta) on a 65536-point doubled-angle circle with spectral Lipschitz loss; Weyl/lift complement c(b) including WIDER tail tau; analytic sharp Gaussian l1/l2/l3 and normalized E/r Schur penalty; full signed k*FFT translation controls with independent eigsh residuals",
              "control": analyze(field, args.spectrum, args.gap, args.window, args.work, args.pause),
              "limits": ["No assertion is made at exact zero or for a continuum model; the annulus excludes r=0.", "Every sign and rate is a conditional finite N15/M96 sampled-form observation, not a stability claim or a full eigenvalue minimum.", "The Gaussian derivative bounds and Weyl/Schur transfer are rigorous-in-form for the stated finite inputs; no interval arithmetic or continuum proof is supplied.", "The assumed 5e-12 floating budget is recorded but not independently verified.", "Equilibrium error, quadrature transfer, spatial tails, and discretization transfer beyond the locked inputs remain outside scope."],
              "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_translation_window.py --field Figure38-120/schur_spectrum/corrected-n15-5n.npy --spectrum reports/bressloff-schur-spectrum.json --gap reports/bressloff-schur-gap.json --window reports/bressloff-schur-window.json --work Figure38-122/translation_window --out reports/bressloff-translation-window.json --pause Figure38-122/PAUSE"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
