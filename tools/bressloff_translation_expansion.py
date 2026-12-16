"""Weak-to-zero translation expansion for the finite N15/M96 physical form.

The base point is the confirmed weak Bloch shift.  The two lowest ordinary H
vectors are used as a moving-mode trial space.  Analytic Gauss derivatives are
projected into that space and the first derivative is relaxed through the
positive orthogonal complement.  The result is a finite sampled diagnostic,
not a stationary or continuum statement.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, eigsh
from scipy.special import roots_legendre

from bressloff_angular_rate import BIAS, MU, Q, SHIFT, make_diagonal
from bressloff_continuum import schedule
from bressloff_schur_spectrum import FourierOperator, high_bound
from bressloff_schur_window import diagonal_lipschitz

N, M = 15, 96
PUBLISHED_FIELD_SHA256 = "7f3e6ba1433be985fcf1759e0e823d1db5b97f03a967708144f7f3e549c5752a"
PUBLISHED_SPECTRUM_NORMALIZED_SHA256 = "efd4c6fd198f916e6d56749ab3781abefc23dd71244b5d45f389514d6639b67f"
WEAK_SHIFT = np.asarray(SHIFT, dtype=float)
RAY = -WEAK_SHIFT / np.linalg.norm(WEAK_SHIFT)
EIGEN_TOL = 1.0e-10
SLACK = 0.8
TRIMMED_ENDPOINT_BOUND = 0.4 * np.exp(-50.0)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_sha256(path):
    """Hash text after normalizing CRLF and bare CR to LF."""
    value = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(value).hexdigest()


def validate_field(field):
    field = np.asarray(field)
    if field.shape != (N, N, M) or not np.isrealobj(field) or not np.isfinite(field).all():
        raise ValueError("expected finite real N15 M96 field")
    return field.astype(float, copy=False)


def validate_shift(shift):
    value = np.asarray(shift, dtype=float)
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ValueError("shift must be a finite two-coordinate vector")
    return value


def raw_translation_columns(field, wave_numbers):
    """Return full Fourier-space translation columns with the common i removed."""
    field = validate_field(field)
    wave_numbers = np.asarray(wave_numbers, dtype=float)
    if wave_numbers.shape != (2, field.shape[0], field.shape[1]):
        raise ValueError("wave-number array must contain signed x and y grids")
    coefficients = np.fft.fft2(field, axes=(0, 1), norm="forward")
    return np.column_stack([(wave_numbers[axis][..., None] * coefficients).ravel()
                            for axis in range(2)])


def _quadrature_geometry(n, m, shift):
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


def diagonal_derivatives(n, m, shift):
    """Return exact quadrature derivatives D_i and D_ij in native shift units."""
    shift = validate_shift(shift)
    u, du, weights = _quadrature_geometry(n, m, shift)
    e1 = np.exp(-0.5 * u * u)
    e9 = np.exp(-4.5 * u * u)
    first_u = -u * e1 + 9.0 * u * e9
    second_u = (u * u - 1.0) * e1 + 9.0 * (1.0 - 9.0 * u * u) * e9
    weighted = weights[None, None, None, :]
    first = np.empty((2, n, n, m), dtype=float)
    for i in range(2):
        first[i] = 0.1 * np.sum(weighted * first_u * du[i][None, None, :, :], axis=3)
    second = np.empty((2, 2, n, n, m), dtype=float)
    for i in range(2):
        for j in range(2):
            second[i, j] = 0.1 * np.sum(weighted * second_u * du[i][None, None, :, :] *
                                        du[j][None, None, :, :], axis=3)
    return first.reshape(2, n * n, m).transpose(1, 2, 0), second.transpose(2, 3, 4, 0, 1).reshape(n * n, m, 2, 2)


def finite_difference_check(n, m, shift, step):
    shift = validate_shift(shift)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be positive and finite")
    order = int(schedule(Q, n)["nodes"])
    analytic_first, analytic_second = diagonal_derivatives(n, m, shift)
    first_errors, second_errors = [], []
    for axis in range(2):
        direction = np.zeros(2)
        direction[axis] = step
        plus = make_diagonal(n, m, Q, tuple(shift + direction), order)
        minus = make_diagonal(n, m, Q, tuple(shift - direction), order)
        center = make_diagonal(n, m, Q, tuple(shift), order)
        first_fd = (plus - minus) / (2.0 * step)
        second_fd = (plus - 2.0 * center + minus) / (step * step)
        analytic_first_axis = analytic_first[..., axis].reshape(n, n, m)
        analytic_second_axis = analytic_second[..., axis, axis].reshape(n, n, m)
        first_errors.append(float(np.max(np.abs(first_fd - analytic_first_axis)) /
                                 max(np.max(np.abs(analytic_first_axis)), 1e-14)))
        second_errors.append(float(np.max(np.abs(second_fd - analytic_second_axis)) /
                                  max(np.max(np.abs(analytic_second_axis)), 1e-14)))
    return {"step": float(step), "first_axis_relative_errors": first_errors,
            "second_axis_relative_errors": second_errors,
            "first_max_relative_error": max(first_errors),
            "second_max_relative_error": max(second_errors)}


def effective_second_order(basis, h0_actions, first_actions, second_projected=None, relaxation=None):
    """Assemble A0, A1 and A2-relaxation after validating a two-mode basis."""
    basis = np.asarray(basis, dtype=float)
    if basis.ndim != 2 or basis.shape[1] != 2 or not np.isfinite(basis).all():
        raise ValueError("basis must be a finite matrix with two columns")
    if np.linalg.norm(basis.T @ basis - np.eye(2), ord=2) > 1e-8:
        raise ValueError("basis is not orthonormal")
    h0_actions = np.asarray(h0_actions, dtype=float)
    first_actions = np.asarray(first_actions, dtype=float)
    if h0_actions.shape != basis.shape or first_actions.shape != (2,) + basis.shape:
        raise ValueError("action dimensions do not match basis")
    a0 = basis.T @ h0_actions
    a1 = np.asarray([basis.T @ first_actions[i] for i in range(2)])
    if second_projected is None:
        second_projected = np.zeros((2, 2, 2, 2))
    if relaxation is None:
        relaxation = np.zeros((2, 2, 2, 2))
    second_projected = np.asarray(second_projected, dtype=float)
    relaxation = np.asarray(relaxation, dtype=float)
    if second_projected.shape != (2, 2, 2, 2) or relaxation.shape != (2, 2, 2, 2):
        raise ValueError("projected second-order arrays must be 2x2x2x2")
    hessian = second_projected - relaxation - np.swapaxes(relaxation, 2, 3)
    hessian = (hessian + np.swapaxes(hessian, 2, 3)) / 2.0
    return {"a0": (a0 + a0.T) / 2.0, "a1": a1,
            "effective_hessian": hessian}


def _project(basis, value):
    return value - basis @ (basis.T @ value)


def _h_derivative_action(operator, derivative, value):
    source = value.reshape(operator.size, operator.m)
    return (-MU * operator.S(operator.S(source) * derivative)).ravel()


def _ordinary_basis(operator):
    dimension = operator.size * operator.m
    seed = np.linspace(1.0, 2.0, dimension)
    seed /= np.linalg.norm(seed)
    linear = LinearOperator((dimension, dimension), matvec=lambda x: operator.H(x.reshape(operator.size, operator.m)).ravel(), dtype=float)
    values, vectors = eigsh(linear, k=4, which="SA", v0=seed, ncv=48, tol=EIGEN_TOL, maxiter=1000)
    order = np.argsort(values)
    basis = vectors[:, order[:2]]
    error = float(np.linalg.norm(basis.T @ basis - np.eye(2), ord=2))
    if error > 1e-8:
        raise ArithmeticError("ordinary low basis is not orthonormal")
    return values[order], basis, error


def _translation_basis(operator):
    wave_numbers = np.stack((operator.k[:, None] * np.ones((1, operator.n)),
                             operator.k[None, :] * np.ones((operator.n, 1))))
    pair = raw_translation_columns(operator.field, wave_numbers)
    if np.linalg.matrix_rank(pair) != 2:
        raise ValueError("exact derivative plane is rank deficient")
    return np.linalg.qr(pair)[0]


def gaussian_third_max():
    """Return the exact scalar envelope for ``|t(3-t^2) exp(-t^2/2)|``."""
    candidates = (0.0, np.sqrt(3.0 - np.sqrt(6.0)),
                  np.sqrt(3.0 + np.sqrt(6.0)))
    values = [abs(t * (3.0 - t * t) * np.exp(-0.5 * t * t))
              for t in candidates]
    return float(max(values))


def third_directional_factor():
    """Return the quadrature and native-direction factor for a unit shift."""
    return float(0.1 * 2.0 * (Q * np.sqrt(1.5)) ** 3)


def third_directional_diagonal_bound():
    """Bound the angular diagonal third derivative in a unit native direction.

    The two Gaussian components have rates one and three.  Their third
    derivatives therefore share the scalar maximum ``gs`` and the safe
    difference envelope is ``(1 + 3**3) * gs``.  The WIDER weights sum to two.
    """
    gs = gaussian_third_max()
    scalar_difference = (1.0 + 3.0 ** 3) * gs
    return float(third_directional_factor() * scalar_difference)


def _zero_certificate(spectrum_path, gap_path):
    spectrum = json.loads(Path(spectrum_path).read_text(encoding="utf-8"))
    zero = spectrum.get("sectors", {}).get("zero", {})
    values = np.asarray(zero.get("eigenvalues", []), dtype=float)
    if values.size != 2 * N * N or not np.isfinite(values).all() or np.any(np.diff(values) < 0):
        raise ValueError("zero spectrum must contain 450 ordered finite values")
    if zero.get("shift") != [0.0, 0.0]:
        raise ValueError("zero spectrum has the wrong shift")
    gap_report = json.loads(Path(gap_path).read_text(encoding="utf-8"))
    row = next((item for item in gap_report.get("rows", []) if item.get("label") == "N15"), None)
    if row is None:
        raise ValueError("N15 Schur-gap row is missing")
    sigma = float(row["high_reconstruction"]["coupling_sigma_upper"])
    high_coercivity = float(zero["complementary_block"]["coercivity"])
    schur_lower = float(values[2] - zero["estimated_error"] - 1.0e-12)
    full_lower = min(schur_lower, high_coercivity) / (1.0 + sigma) ** 2
    return {"ordinary_schur_third": float(values[2]), "estimated_error": float(zero["estimated_error"]),
            "schur_lower": schur_lower, "high_block_lower": high_coercivity,
            "lifting_norm_upper": sigma,
            "full_complement_lower_by_weyl": full_lower,
            "ordering_statement": "The complete zero Schur spectrum supplies the third ordinary value. The gap-report lifting norm transfers it by the stated congruence factor. Raw constrained eigsh is diagnostic only and is not used as a lower bound."}


def _complement_relaxation(operator, basis, first_actions):
    dimension = operator.size * operator.m
    def complement_action(value):
        projected = _project(basis, value)
        image = operator.H(projected.reshape(operator.size, operator.m)).ravel()
        return _project(basis, image) + basis @ (basis.T @ value)
    linear = LinearOperator((dimension, dimension), matvec=complement_action, dtype=float)
    relaxation = np.empty((2, 2, 2, 2), dtype=float)
    solutions = []
    residuals = []
    for i in range(2):
        columns = []
        for j in range(2):
            rhs = _project(basis, first_actions[i][:, j])
            solution, info = cg(linear, rhs, rtol=1e-10, atol=0.0, maxiter=600)
            if info != 0:
                raise ArithmeticError(f"complement solve failed for derivative {i}, mode {j}: {info}")
            columns.append(solution)
            residuals.append(float(np.linalg.norm(complement_action(solution) - rhs) /
                               max(np.linalg.norm(rhs), 1e-300)))
        solutions.append(np.column_stack(columns))
    for i in range(2):
        for j in range(2):
            relaxation[i, j] = first_actions[i].T @ solutions[j]
    relaxation = (relaxation + np.swapaxes(relaxation, 2, 3)) / 2.0
    return relaxation, max(residuals), solutions


def _zero_analysis(field, spectrum_path, gap_path, work):
    operator = FourierOperator(field, (0.0, 0.0))
    values, basis, orth_error = _ordinary_basis(operator)
    exact_plane = _translation_basis(operator)
    overlap = np.linalg.svd(exact_plane.conj().T @ basis, compute_uv=False)
    translation_residuals = [float(np.linalg.norm(operator.H(exact_plane[:, j].reshape(operator.size, operator.m))))
                             for j in range(2)]
    h0_actions = np.column_stack([operator.H(basis[:, j].reshape(operator.size, operator.m)).ravel() for j in range(2)])
    first_diag, second_diag = diagonal_derivatives(N, M, (0.0, 0.0))
    first_actions = np.empty((2, basis.shape[0], 2), dtype=float)
    second_projected = np.empty((2, 2, 2, 2), dtype=float)
    for i in range(2):
        for j in range(2):
            first_actions[i, :, j] = _h_derivative_action(operator, first_diag[:, :, i], basis[:, j])
        for j in range(i, 2):
            projected = np.column_stack([_h_derivative_action(operator, second_diag[:, :, i, j], basis[:, k]) for k in range(2)])
            second_projected[i, j] = basis.T @ projected
            second_projected[j, i] = second_projected[i, j]
    relaxation, solve_residual, _ = _complement_relaxation(operator, basis, first_actions)
    expansion = effective_second_order(basis, h0_actions, first_actions, second_projected, relaxation)
    a0 = expansion["a0"]
    baseline_residual = float(np.linalg.norm(h0_actions - basis @ a0, ord=2))
    a1 = expansion["a1"]
    direction = WEAK_SHIFT / np.linalg.norm(WEAK_SHIFT)
    a1_direction = sum(direction[i] * a1[i] for i in range(2))
    hessian_direction = sum(direction[i] * direction[j] * expansion["effective_hessian"][i, j]
                            for i in range(2) for j in range(2))
    spectrum_certificate = _zero_certificate(spectrum_path, gap_path)
    projected_max = float(np.linalg.eigvalsh((a0 + a0.T) / 2.0)[-1])
    basis_allowance = baseline_residual
    weyl_residual = basis_allowance + float(np.linalg.norm(a1_direction, ord=2)) * np.linalg.norm(WEAK_SHIFT)
    weyl_gap_after_basis_allowance = spectrum_certificate["full_complement_lower_by_weyl"] - basis_allowance
    weyl_ordering = projected_max < weyl_gap_after_basis_allowance
    third_bound = third_directional_diagonal_bound()
    third_h_bound = MU * operator.upper ** 2 * third_bound
    variation = MU * operator.upper ** 2 * diagonal_lipschitz(N, M, (0.0, 0.0), 0.0)
    controls = []
    fractions = (0.0, 1.0 / 64.0, 1.0 / 16.0, 1.0 / 4.0, 1.0 / 2.0, 1.0)
    for iteration, fraction in enumerate(fractions):
        distance = fraction * np.linalg.norm(WEAK_SHIFT)
        shift = distance * direction
        shifted = FourierOperator(field, tuple(shift))
        linear = LinearOperator((basis.shape[0], basis.shape[0]), matvec=lambda x, op=shifted: op.H(x.reshape(op.size, op.m)).ravel(), dtype=float)
        actual, vectors = eigsh(linear, k=4, which="SA", v0=basis[:, 0], ncv=48, tol=EIGEN_TOL, maxiter=1000)
        order = np.argsort(actual)
        actual, vectors = actual[order], vectors[:, order]
        residuals = [float(np.linalg.norm(linear @ vectors[:, j] - actual[j] * vectors[:, j])) for j in range(4)]
        predicted = np.linalg.eigvalsh(a0 + distance * a1_direction + 0.5 * distance ** 2 * hessian_direction)
        controls.append({"fraction_of_weak_shift": fraction, "distance_native": float(distance),
                         "shift": shift.tolist(), "predicted_first_two": predicted.tolist(),
                         "actual_first_four": actual.tolist(), "absolute_errors_first_two":
                         np.abs(predicted - actual[:2]).tolist(), "eigsh_residuals": residuals})
        (work / "status.txt").write_text(f"running; pid={os.getpid()}; iterations={iteration+1}; results=zero-centered controls\n", encoding="utf-8")
    third_remainder_at_weak = third_h_bound * np.linalg.norm(WEAK_SHIFT) ** 3 / 6.0
    return {"base_shift": [0.0, 0.0], "ray_direction_to_weak": direction.tolist(),
            "exact_derivative_plane_overlap_singular_values": overlap.tolist(),
            "exact_full_translation_plane_h_residuals": translation_residuals,
            "exact_full_translation_plane_max_h_residual": max(translation_residuals),
            "projected_first_derivative": a1.tolist(),
            "projected_first_derivative_direction": a1_direction.tolist(),
            "first_order_projection_norm": float(np.linalg.norm(a1_direction, ord=2)),
            "ordinary_eigenvalues_first_four": values.tolist(),
            "ordinary_low_projected_eigenvalues": np.linalg.eigvalsh(a0).tolist(),
            "ordinary_low_basis_orthonormality_error": orth_error,
            "baseline_invariance_residual": baseline_residual,
            "complement_solve_max_relative_residual": solve_residual,
            "effective_hessian_direction": hessian_direction.tolist(),
            "relaxed_quadratic_coefficient_direction": (0.5 * hessian_direction).tolist(),
            "intercept_statement": "The zero-centered intercept is the measured ordinary H block, not an asserted exact zero. Its nonzero values and baseline residual are reported separately from Schur uncertainty.",
            "intercept_uncertainty_scale": baseline_residual,
            "zero_schur_certificate": spectrum_certificate,
            "weyl_projected_max": projected_max, "weyl_residual": weyl_residual,
            "weyl_approximate_basis_allowance": basis_allowance,
            "weyl_gap_after_basis_allowance": weyl_gap_after_basis_allowance,
            "weyl_ordering_satisfied": bool(weyl_ordering),
            "raw_constrained_eigsh_gap_not_used_as_lower_bound": True,
            "gaussian_third_scalar_max": gaussian_third_max(),
            "third_directional_quadrature_factor": third_directional_factor(),
            "third_derivative_bound_formula": "0.1*sum(weights)*(1+3^3)*gs*(Q*sqrt(1.5))^3, with sum(weights)=2",
            "third_directional_diagonal_envelope": third_bound,
            "third_directional_H_envelope": third_h_bound,
            "variation_bound_per_native_shift": variation,
            "third_remainder_bound_at_weak_distance": third_remainder_at_weak,
            "remainder_limit": "The third Gaussian envelope and endpoint allowance bound the direct multiplier Taylor remainder. A uniform resolvent-difference bound for the relaxed term over the full interval was not established, so sampled consistency is not promoted to a neighborhood positivity bound.",
            "controls": controls}


def analyze(field, spectrum_path, work):
    field = validate_field(field)
    if normalized_sha256(spectrum_path) != PUBLISHED_SPECTRUM_NORMALIZED_SHA256:
        raise ValueError("spectrum LF/CRLF-normalized content is not the confirmed complete N15 report")
    operator = FourierOperator(field, tuple(WEAK_SHIFT))
    values, basis, orth_error = _ordinary_basis(operator)
    h0_actions = np.column_stack([operator.H(basis[:, j].reshape(operator.size, operator.m)).ravel() for j in range(2)])
    first_diag, second_diag = diagonal_derivatives(N, M, WEAK_SHIFT)
    first_actions = np.empty((2, basis.shape[0], 2), dtype=float)
    second_projected = np.empty((2, 2, 2, 2), dtype=float)
    for i in range(2):
        for j in range(2):
            first_actions[i, :, j] = _h_derivative_action(operator, first_diag[:, :, i], basis[:, j])
        for j in range(i, 2):
            projected = np.column_stack([_h_derivative_action(operator, second_diag[:, :, i, j], basis[:, k]) for k in range(2)])
            second_projected[i, j] = basis.T @ projected
            second_projected[j, i] = second_projected[i, j]
    relaxation, solve_residual, _ = _complement_relaxation(operator, basis, first_actions)
    expansion = effective_second_order(basis, h0_actions, first_actions, second_projected, relaxation)
    a0 = expansion["a0"]
    residual = float(np.linalg.norm(h0_actions - basis @ a0, ord=2))
    h0_eigs = np.linalg.eigvalsh(a0)
    def complement_gap_action(value):
        projected = _project(basis, value)
        image = _project(basis, operator.H(projected.reshape(operator.size, operator.m)).ravel())
        return image + basis @ (basis.T @ value)
    complement = LinearOperator((basis.shape[0], basis.shape[0]), matvec=complement_gap_action, dtype=float)
    complement_value = float(eigsh(complement, k=1, which="SA", v0=_project(basis, np.linspace(1.0, 2.0, basis.shape[0])), ncv=48, tol=EIGEN_TOL, maxiter=1000, return_eigenvectors=False)[0])
    high = high_bound(operator)
    derivative_check = finite_difference_check(N, M, WEAK_SHIFT, 1e-5)
    direction = RAY
    hessian_direction = sum(direction[i] * direction[j] * expansion["effective_hessian"][i, j] for i in range(2) for j in range(2))
    linear_direction = sum(direction[i] * expansion["a1"][i] for i in range(2))
    def predicted(distance):
        return np.linalg.eigvalsh(a0 + distance * linear_direction + 0.5 * distance * distance * hessian_direction)
    variation_bound = MU * high["slope_range"][1] ** 2 * diagonal_lipschitz(N, M, WEAK_SHIFT, 0.0)
    crude_limit = min(float(np.min(h0_eigs)), complement_value) / max(variation_bound, 1e-300)
    radius = float(SLACK * min(crude_limit, np.linalg.norm(WEAK_SHIFT)))
    controls = []
    work.mkdir(parents=True, exist_ok=True)
    for iteration, fraction in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
        distance = fraction * radius
        shift = WEAK_SHIFT + distance * direction
        shifted = FourierOperator(field, tuple(shift))
        linear = LinearOperator((basis.shape[0], basis.shape[0]), matvec=lambda x, op=shifted: op.H(x.reshape(op.size, op.m)).ravel(), dtype=float)
        actual, _ = eigsh(linear, k=4, which="SA", v0=np.column_stack([basis, np.ones((basis.shape[0], 2))])[:, 0], ncv=48, tol=EIGEN_TOL, maxiter=1000)
        actual.sort()
        controls.append({"distance_native": float(distance), "shift": shift.tolist(),
                         "predicted_first_two": predicted(distance).tolist(),
                         "actual_first_four": actual.tolist()})
        (work / "status.txt").write_text(f"running; pid={os.getpid()}; iterations={iteration+1}; results=direct eigsh controls\n", encoding="utf-8")
    weak_result = {"base_shift": WEAK_SHIFT.tolist(), "ray_to_zero": direction.tolist(),
            "shift_metric": "Euclidean norm in native WIDER shift coordinates",
            "untrimmed_cutoff": {"implemented_symbol": "Gauss quadrature with |u|>10 endpoint trim",
                                 "additive_two_endpoint_bound": float(TRIMMED_ENDPOINT_BOUND)},
            "ordinary_eigenvalues_first_four": values.tolist(), "ordinary_low_basis_orthonormality_error": orth_error,
            "ordinary_low_projected_eigenvalues": h0_eigs.tolist(), "baseline_invariance_residual": residual,
            "analytic_diagonal_finite_difference": derivative_check, "complement_gap_eigsh": complement_value,
            "complement_solve_max_relative_residual": solve_residual, "high_coercivity": high,
            "projected_first_derivative": expansion["a1"].tolist(),
            "effective_hessian": expansion["effective_hessian"].tolist(),
            "complement_relaxation": relaxation.tolist(), "directional_linear": linear_direction.tolist(),
            "directional_hessian": hessian_direction.tolist(), "global_variation_bound_per_native_shift": variation_bound,
            "conservative_radius_to_zero": radius,
            "certificate": {"status": "conditional_finite_sampled_model",
                            "remainder_limit": "No third-shift derivative envelope is promoted to a positivity certificate. The radius is a conservative variation-scale diagnostic and direct controls are required.",
                            "crude_scale_before_slack": crude_limit, "safety_slack": SLACK,
                            "denominator_floor": 1.0e-300},
            "direct_eigsh_controls": controls}
    zero_result = _zero_analysis(field, spectrum_path,
                                 Path(spectrum_path).with_name("bressloff-schur-gap.json"), work)
    return {"weak_local": weak_result, "zero_centered": zero_result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--spectrum", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.field) != PUBLISHED_FIELD_SHA256:
        raise ValueError("field is not the confirmed corrected N15 M96 input")
    field = validate_field(np.load(args.field, allow_pickle=False))
    result = {"format": "bressloff-translation-expansion-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "finite weak-to-zero two-mode expansion",
              "public_claim_level": "conditional finite N15/M96 sampled-form diagnostic",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
              "stability_claim_allowed": False, "q": Q, "mu": MU, "bias": BIAS, "n": N, "m": M,
              "input": {"path": "Figure38-120/schur_spectrum/corrected-n15-5n.npy", "shape": list(field.shape),
                        "sha256": sha256(args.field)}, "spectrum_source": "reports/bressloff-schur-spectrum.json",
              "source_hash_guards": {"spectrum_binary_sha256": sha256(args.spectrum),
                                     "spectrum_normalized_lf_sha256": normalized_sha256(args.spectrum),
                                     "crlf_normalization_policy": "CRLF and bare CR are normalized to LF before the source guard"},
              "prior_controls": ["reports/bressloff-schur-gap.json", "reports/bressloff-schur-window.json",
                                  "reports/bressloff-schur-spectrum.json sector zero with 450 ordered values"],
              "method": "ordinary H eigsh k=4 with deterministic v0 and ncv=48; analytic Gauss first/second shift derivatives; positive-complement first-order relaxation; direct full-H eigsh controls",
              "control": analyze(field, args.spectrum, args.work),
              "limits": ["N15/M96 finite WIDER band and one ray from the confirmed weak shift toward zero", "The effective second-order expansion is a model of the two-mode block and is not a full spectral certificate", "No stationary, continuum, calibration, or global stability claim follows"],
              "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_translation_expansion.py --field Figure38-120/schur_spectrum/corrected-n15-5n.npy --spectrum reports/bressloff-schur-spectrum.json --work Figure38-122/translation_expansion --out reports/bressloff-translation-expansion.json"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "status.txt").write_text(f"finished; pid={os.getpid()}; iterations=11; results=verified weak and zero controls\n", encoding="utf-8")


if __name__ == "__main__":
    main()
