"""Two-slow-mode finite N15/M96 weak-shift window control.

This study imports the locked 1.20/1.21 operators read-only.  It computes the
ordinary full-H low eigenspace independently, then uses a certified block
bound and a 2-by-2 determinant test for a local sampled-form window.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.special import roots_legendre
from scipy.sparse.linalg import LinearOperator, eigsh

from bressloff_angular_rate import MU, Q, SHIFT, make_diagonal
from bressloff_continuum import schedule
from bressloff_schur_patch import (BASE_SCHUR_ERROR, CONFIRMED_HIGH_COERCIVITY,
                                   CONFIRMED_SLOPE_RANGE, INERTIA_MARGIN,
                                   PUBLISHED_FIELD_SHA256, TRIMMED_ENDPOINT_BOUND,
                                   coupling_data, curvature_envelope, diagonal_lipschitz)
from bressloff_schur_spectrum import FourierOperator, high_bound


N, M = 15, 96
SLACK = 0.90
EIGEN_TOL = 1.0e-10
PUBLISHED_SPECTRUM_SHA256 = "671b7977fba4ff36a16c8dc3edafd6ff4ea94e54179a23357cc190c9365c5f67"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_window_inputs(field, shift):
    field = np.asarray(field)
    shift = np.asarray(shift, dtype=float)
    if field.shape != (N, N, M) or not np.isrealobj(field) or not np.isfinite(field).all():
        raise ValueError("expected finite real N15 M96 field")
    if shift.shape != (2,) or not np.isfinite(shift).all():
        raise ValueError("shift must be a finite two-coordinate vector")
    return field.astype(float, copy=False), tuple(float(x) for x in shift)


def two_by_two_margin(matrix, error):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all() or error < 0:
        raise ValueError("expected finite 2-by-2 matrix and nonnegative error")
    matrix = (matrix + matrix.T) / 2.0 - float(error) * np.eye(2)
    if matrix[0, 0] <= 0 or np.linalg.det(matrix) <= 0:
        return float(min(np.linalg.eigvalsh(matrix)[0], 0.0))
    return float(np.linalg.det(matrix) / max(matrix[0, 0] + matrix[1, 1], 1e-300))


def window_bound(matrix, residual, radius):
    matrix = np.asarray(matrix, dtype=float)
    residual = np.asarray(residual, dtype=float)
    if matrix.shape != (2, 2) or residual.ndim != 2 or residual.shape[1] != 2:
        raise ValueError("window block dimensions do not match")
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and nonnegative")
    return two_by_two_margin(matrix, float(np.linalg.norm(residual)) * radius)


def validate_weyl_ordering(projected_block, full_lower, residual):
    projected_block = np.asarray(projected_block, dtype=float)
    if projected_block.shape != (2, 2) or not np.isfinite(projected_block).all():
        raise ValueError("projected block is not a finite 2-by-2 matrix")
    if not np.isfinite(full_lower) or not np.isfinite(residual) or residual < 0:
        raise ValueError("invalid Weyl ordering inputs")
    largest = float(np.linalg.eigvalsh((projected_block + projected_block.T) / 2.0)[-1])
    if not largest < full_lower - residual:
        raise ValueError("required max eig(U.T H U) < g-residual ordering failed")
    return largest


def _derivative_diagonal(n, m, shift):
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
    fprime = -np.exp(-0.5 * u * u) + 9.0 * np.exp(-4.5 * u * u)
    du_x = Q * co
    du_y = Q * (np.cos(angle) * co + np.sin(angle) * si)
    weights = weights[None, None, None, :]
    dx = 0.1 * np.sum(weights * fprime * u * du_x[None, None, :, :], axis=3)
    dy = 0.1 * np.sum(weights * fprime * u * du_y[None, None, :, :], axis=3)
    return dx.reshape(n * n, m), dy.reshape(n * n, m)


def _h_action(operator, flat):
    return operator.H(flat.reshape(operator.size, operator.m)).ravel()


def ordinary_low_basis(operator):
    size = operator.size * operator.m
    seed = np.linspace(1.0, 2.0, size)
    seed /= np.linalg.norm(seed)
    linear = LinearOperator((size, size), matvec=lambda value: _h_action(operator, value), dtype=float)
    values, vectors = eigsh(linear, k=4, which="SA", v0=seed, ncv=48,
                            tol=EIGEN_TOL, maxiter=1000)
    order = np.argsort(values)
    basis = vectors[:, order[:2]]
    orth_error = float(np.linalg.norm(basis.T @ basis - np.eye(2), ord=2))
    if orth_error > 1.0e-8:
        raise ArithmeticError("ordinary low basis is not orthonormal")
    return values[order], basis


def _projected_derivatives(operator, basis):
    projected, crosses = [], []
    fields = [basis[:, column].reshape(operator.size, operator.m) for column in range(2)]
    for derivative in _derivative_diagonal(operator.n, operator.m, operator.shift):
        action = []
        for value in fields:
            sx = operator.S(value)
            action.append((-MU * operator.S(sx * derivative)).ravel())
        action = np.column_stack(action)
        projected.append(basis.T @ action)
        crosses.append(float(np.linalg.norm(action - basis @ (basis.T @ action), ord=2)))
    return projected, crosses


def _global_delta(radius, slope_max, lipschitz_zero):
    return float(MU * slope_max * slope_max *
                 (lipschitz_zero * radius +
                  curvature_envelope() * radius * radius + TRIMMED_ENDPOINT_BOUND))


def _certificate(radius, a0, projected, cross, g, slope_max, residual, lipschitz_zero=None):
    if lipschitz_zero is None:
        lipschitz_zero = diagonal_lipschitz(N, M, SHIFT, 0.0)
    endpoint = MU * slope_max * slope_max * TRIMMED_ENDPOINT_BOUND
    hessian = MU * slope_max * slope_max * curvature_envelope() * radius * radius + endpoint
    projected_error = radius * np.sqrt(sum(np.linalg.norm(value, ord="fro") ** 2 for value in projected)) + hessian
    cross_error = residual + radius * float(np.sqrt(np.sum(np.asarray(cross) ** 2))) + hessian
    complement = g - residual - _global_delta(radius, slope_max, lipschitz_zero)
    if complement <= 0:
        return -np.inf, {"complement_lower": complement, "projected_error": projected_error,
                         "cross_error": cross_error}
    validate_weyl_ordering(a0, g, residual)
    if float(np.linalg.eigvalsh((a0 + a0.T) / 2.0)[-1]) >= complement:
        return -np.inf, {"complement_lower": complement, "projected_error": projected_error,
                         "cross_error": cross_error, "weyl_ordering": False}
    effective = (a0 + a0.T) / 2.0 - (projected_error + cross_error * cross_error / complement) * np.eye(2)
    margin = two_by_two_margin(effective, 0.0)
    return float(margin), {"complement_lower": complement, "projected_error": projected_error,
                          "cross_error": cross_error, "effective_block": effective.tolist(),
                          "weyl_ordering": True,
                          "determinant": float(np.linalg.det(effective)),
                          "principal_minor": float(effective[0, 0])}


def _max_radius(a0, projected, cross, g, slope_max, residual, lipschitz_zero):
    high = 1.0e-2
    if _certificate(0.0, a0, projected, cross, g, slope_max, residual, lipschitz_zero)[0] <= 0:
        return 0.0, {}
    for _ in range(60):
        if _certificate(high, a0, projected, cross, g, slope_max, residual, lipschitz_zero)[0] <= 0:
            break
        high *= 2.0
    low = 0.0
    for _ in range(70):
        mid = (low + high) / 2.0
        if _certificate(mid, a0, projected, cross, g, slope_max, residual, lipschitz_zero)[0] > 0:
            low = mid
        else:
            high = mid
    radius = SLACK * low
    return radius, _certificate(radius, a0, projected, cross, g, slope_max, residual, lipschitz_zero)[1]


def analyze(field, spectrum_path):
    field, center = validate_window_inputs(field, SHIFT)
    if not Path(spectrum_path).is_file() or sha256(spectrum_path) != PUBLISHED_SPECTRUM_SHA256:
        raise ValueError("spectrum path is unreadable")
    operator = FourierOperator(field, center)
    high = high_bound(operator)
    if not np.allclose(high["slope_range"], CONFIRMED_SLOPE_RANGE, rtol=1e-10, atol=1e-12):
        raise ValueError("field slope does not match confirmed N15 spectrum")
    coupling = coupling_data(field, center)
    spectrum = json.loads(Path(spectrum_path).read_text(encoding="utf-8"))
    weak = spectrum["sectors"]["weak"]
    if weak["shift"] != list(SHIFT) or weak["n"] != N or weak["m"] != M:
        raise ValueError("unconfirmed spectrum coordinates")
    if not np.isclose(weak["complementary_block"]["coercivity"], CONFIRMED_HIGH_COERCIVITY, rtol=1e-10):
        raise ValueError("unconfirmed high coercivity")
    eigen_spectrum = np.asarray(weak["eigenvalues"], dtype=float)
    if (eigen_spectrum.size != N * N * 2 or not np.isfinite(eigen_spectrum).all() or
            np.any(np.diff(eigen_spectrum) < 0)):
        raise ValueError("expected complete ordered 450-eigenvalue Schur spectrum")
    schur3 = float(weak["eigenvalues"][2] - weak["estimated_error"] - INERTIA_MARGIN)
    g = min(schur3, high["coercivity"]) / (1.0 + coupling["spectral_bound"] / high["coercivity"]) ** 2
    eigenvalues, basis = ordinary_low_basis(operator)
    h0 = np.column_stack([operator.H(basis[:, column].reshape(operator.size, operator.m)).ravel()
                          for column in range(2)])
    a0 = basis.T @ h0
    residual = float(np.linalg.norm(h0 - basis @ a0, ord=2))
    orthonormality_error = float(np.linalg.norm(basis.T @ basis - np.eye(2), ord=2))
    if orthonormality_error > 1.0e-8:
        raise ArithmeticError("ordinary low basis failed orthonormality check")
    ordering_largest = validate_weyl_ordering(a0, g, residual)
    projected, cross = _projected_derivatives(operator, basis)
    lipschitz_zero = diagonal_lipschitz(N, M, SHIFT, 0.0)
    radius, certificate = _max_radius(a0, projected, cross, g, high["slope_range"][1], residual,
                                      lipschitz_zero)
    controls = []
    for factor, direction in ((0.0, (0.0, 0.0)), (0.5, (1.0, 0.0)), (1.0, (1.0, 0.0)),
                              (1.0, (-1.0, 0.0)), (1.0, (0.0, 1.0)), (1.0, (0.0, -1.0))):
        shift = np.asarray(SHIFT) + factor * radius * np.asarray(direction)
        shifted = FourierOperator(field, tuple(shift))
        values, _ = ordinary_low_basis(shifted)
        controls.append({"shift": shift.tolist(), "eigenvalues_first_four": values.tolist(),
                         "minimum_first_four": float(values.min())})
    return {"n": N, "m": M, "base_shift": list(SHIFT), "radius_euclidean": radius,
            "safety_slack": SLACK, "ordinary_eigenvalues_first_four": eigenvalues.tolist(),
            "ordinary_basis_residual": residual, "orthonormality_error": orthonormality_error,
            "weyl_projected_max_eigenvalue": ordering_largest, "third_schur_lower": schur3,
            "full_third_lower_g": g, "high_coercivity": high["coercivity"],
            "coupling_ratio": coupling["spectral_bound"] / high["coercivity"],
            "projected_derivative_frobenius_norms":[float(np.linalg.norm(x, ord="fro")) for x in projected],
            "cross_derivative_norms": cross, "certificate": certificate,
            "global_lipschitz_at_zero": lipschitz_zero,
            "curvature_envelope": curvature_envelope(), "trimmed_endpoint_additive": TRIMMED_ENDPOINT_BOUND,
            "shifted_eigsh_controls": controls,
            "comparison_crude_patch_radius": 1.34853420252216e-6}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--spectrum", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.field) != PUBLISHED_FIELD_SHA256:
        raise ValueError("field is not the confirmed generated N15/M96 input")
    field = np.load(args.field, allow_pickle=False)
    report = {"format":"bressloff-schur-window-v1", "model_family":"bressloff_orientation_hypercolumn",
              "source_key":"bressloff-2001", "implementation_status":"conditional finite two-mode weak-shift window",
              "public_claim_level":"conditional finite N15/M96 sampled-form diagnostic",
              "rights_status":"generated summary metrics only", "calibration_claim_allowed":False,
              "stability_claim_allowed":False,
              "method":"ordinary H eigsh k=4 SA with deterministic v0/ncv=48; two-mode projected derivative determinant certificate",
              "input":{"path":"Figure38-120/schur_spectrum/corrected-n15-5n.npy","shape":list(field.shape),"sha256":sha256(args.field)},
              "spectrum_source":"reports/bressloff-schur-spectrum.json", "control":analyze(field,args.spectrum),
              "limits":["N15/M96 finite WIDER band and one confirmed weak shift only","third-Schur and coupling inputs are inherited from confirmed generated report","floating-point eigsh and analytic envelope margins are explicit; no continuum or global stability claim"],
              "reproducible_cli":"$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_schur_window.py --field Figure38-120/schur_spectrum/corrected-n15-5n.npy --spectrum reports/bressloff-schur-spectrum.json --out reports/bressloff-schur-window.json"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
