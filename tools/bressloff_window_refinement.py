"""N21 refinement of the finite weak-shift two-mode window control."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from bressloff_angular_rate import MU, Q, SHIFT
from bressloff_schur_spectrum import FourierOperator, high_bound, periodize_even
from bressloff_schur_window import (TRIMMED_ENDPOINT_BOUND, curvature_envelope,
                                    diagonal_lipschitz, two_by_two_margin,
                                    validate_weyl_ordering, _derivative_diagonal)


N, M = 21, 96
SLACK = 0.90
EIGEN_TOL = 1.0e-10
FIELD_SHA256 = "6e07fe178c6fac89faf689cf6b87624a2e9a9a60b086a9d2b0a1847a77b66b63"
SPECTRUM_LF_SHA256 = "872dc39255deb81859ab351994d2a0c24fedbcf16873b6ec0657bd1a2b09c42d"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_lf(path):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def validate_n21_field(field, shift):
    field = np.asarray(field)
    shift = np.asarray(shift, dtype=float)
    if field.shape != (N, N, M) or not np.isrealobj(field) or not np.isfinite(field).all():
        raise ValueError("expected finite real N21 M96 field")
    if shift.shape != (2,) or not np.isfinite(shift).all() or not np.allclose(shift, SHIFT, atol=1e-14, rtol=0):
        raise ValueError("expected the confirmed weak native shift")
    if np.max(np.abs(periodize_even(field) - field)) > 1e-10:
        raise ValueError("field must be inversion-even")
    return field.astype(float, copy=False)


def validate_n21_spectrum(weak):
    values = np.asarray(weak.get("eigenvalues", []), dtype=float)
    if (weak.get("n") != N or weak.get("m") != M or
            not np.allclose(weak.get("shift"), SHIFT, atol=1e-14, rtol=0) or
            values.size != 2 * N * N or not np.isfinite(values).all() or
            np.any(np.diff(values) < 0)):
        raise ValueError("expected complete ordered 882-value N21 weak spectrum")
    return values


def verify_orthonormal(basis):
    basis = np.asarray(basis, dtype=float)
    if basis.ndim != 2 or basis.shape[1] != 2 or not np.isfinite(basis).all():
        raise ValueError("expected a finite two-column basis")
    error = float(np.linalg.norm(basis.T @ basis - np.eye(2), ord=2))
    if error > 1e-8:
        raise ValueError("ordinary low basis is not orthonormal")
    return error


def _h_action(operator, value):
    return operator.H(value.reshape(operator.size, operator.m)).ravel()


def ordinary_low_basis(operator):
    size = operator.size * operator.m
    seed = np.linspace(1.0, 2.0, size)
    seed /= np.linalg.norm(seed)
    linear = LinearOperator((size, size), matvec=lambda value: _h_action(operator, value), dtype=float)
    values, vectors = eigsh(linear, k=4, which="SA", v0=seed, ncv=48,
                            tol=EIGEN_TOL, maxiter=1200)
    order = np.argsort(values)
    basis = vectors[:, order[:2]]
    verify_orthonormal(basis)
    return values[order], basis


def coupling_data(operator, batch_size=32):
    """Build QHP in column batches and obtain its exact Gram spectrum."""
    basis = operator.basis
    rows = operator.size * operator.m
    columns = operator.size * basis.shape[1]
    blocks = []
    for start in range(0, columns, batch_size):
        stop = min(start + batch_size, columns)
        block = np.empty((rows, stop - start), dtype=float)
        for offset, column in enumerate(range(start, stop)):
            value = np.zeros((operator.size, operator.m), dtype=float)
            value[column // basis.shape[1]] = basis[:, column % basis.shape[1]]
            image = operator.H(value)
            low = (image @ basis) @ basis.T
            block[:, offset] = (image - low).ravel()
        blocks.append(block)
    matrix = np.hstack(blocks)
    gram = matrix.T @ matrix
    gram = (gram + gram.T) / 2.0
    eigenvalues = np.linalg.eigvalsh(gram)
    frobenius_squared = float(np.trace(gram))
    frobenius_squared = float(np.sum(matrix * matrix))
    crosscheck = abs(frobenius_squared - float(np.trace(gram))) / max(frobenius_squared, 1e-300)
    return {"matrix_shape": [rows, columns], "spectral_norm": float(np.sqrt(max(eigenvalues[-1], 0.0))),
            "spectral_bound": float(np.sqrt(max(eigenvalues[-1], 0.0)) * (1.0 + 2.0e-14)),
            "gram_max_eigenvalue": float(eigenvalues[-1]), "frobenius_norm": float(np.sqrt(frobenius_squared)),
            "frobenius_crosscheck_error": float(crosscheck), "batch_size": batch_size,
            "memory_note": "B retained as 42336x882 float64 (about 300 MB); below 1.5 GB limit"}


def _derivative_actions(operator, basis):
    projected, crosses = [], []
    fields = [basis[:, column].reshape(operator.size, operator.m) for column in range(2)]
    for derivative in _derivative_diagonal(operator.n, operator.m, operator.shift):
        action = np.column_stack([-MU * operator.S(operator.S(value) * derivative).ravel()
                                  for value in fields])
        projected.append(basis.T @ action)
        crosses.append(float(np.linalg.norm(action - basis @ (basis.T @ action), ord=2)))
    return projected, crosses


def _global_delta(radius, slope_max, lipschitz_zero):
    return float(MU * slope_max * slope_max *
                 (lipschitz_zero * radius + curvature_envelope() * radius * radius + TRIMMED_ENDPOINT_BOUND))


def _certificate(radius, a0, projected, cross, g, slope_max, residual, lipschitz_zero):
    endpoint = MU * slope_max * slope_max * TRIMMED_ENDPOINT_BOUND
    hessian = MU * slope_max * slope_max * curvature_envelope() * radius * radius + endpoint
    projected_error = radius * np.sqrt(sum(np.linalg.norm(value, ord="fro") ** 2 for value in projected)) + hessian
    cross_error = residual + radius * float(np.sqrt(np.sum(np.asarray(cross) ** 2))) + hessian
    complement = g - residual - _global_delta(radius, slope_max, lipschitz_zero)
    if complement <= 0:
        return -np.inf, {"complement_lower": complement, "cross_error": cross_error}
    validate_weyl_ordering(a0, g, residual)
    if np.linalg.eigvalsh((a0 + a0.T) / 2.0)[-1] >= complement:
        return -np.inf, {"complement_lower": complement, "cross_error": cross_error, "weyl_ordering": False}
    effective = (a0 + a0.T) / 2.0 - (projected_error + cross_error * cross_error / complement) * np.eye(2)
    return two_by_two_margin(effective, 0.0), {"complement_lower": complement,
        "projected_error": projected_error, "cross_error": cross_error,
        "determinant": float(np.linalg.det(effective)), "principal_minor": float(effective[0, 0]),
        "weyl_ordering": True}


def _max_radius(a0, projected, cross, g, slope_max, residual, lipschitz_zero):
    low, high = 0.0, 1.0e-2
    if _certificate(0.0, a0, projected, cross, g, slope_max, residual, lipschitz_zero)[0] <= 0:
        return 0.0, {}
    while _certificate(high, a0, projected, cross, g, slope_max, residual, lipschitz_zero)[0] > 0:
        high *= 2.0
    for _ in range(70):
        mid = (low + high) / 2.0
        if _certificate(mid, a0, projected, cross, g, slope_max, residual, lipschitz_zero)[0] > 0:
            low = mid
        else:
            high = mid
    radius = SLACK * low
    return radius, _certificate(radius, a0, projected, cross, g, slope_max, residual, lipschitz_zero)[1]


def analyze(field, spectrum_path):
    field = validate_n21_field(field, SHIFT)
    if not Path(spectrum_path).is_file() or sha256_lf(spectrum_path) != SPECTRUM_LF_SHA256:
        raise ValueError("spectrum report hash is not the verified LF-normalized N21 report")
    report = json.loads(Path(spectrum_path).read_text(encoding="utf-8"))
    weak = report["sectors"]["weak"]
    values = validate_n21_spectrum(weak)
    if (weak.get("physical_relative_error", np.inf) > 1e-10 or
            weak.get("imaginary_slope_max", np.inf) > 1e-12):
        raise ValueError("verified report does not pass its H/S Fourier reconstruction guard")
    operator = FourierOperator(field, SHIFT)
    high = high_bound(operator)
    reported_high = weak["complementary_block"]
    if (not np.allclose(high["coercivity"], reported_high["coercivity"], rtol=1e-10) or
            not np.allclose(high["slope_range"], reported_high["slope_range"], rtol=1e-10)):
        raise ValueError("recomputed N21 high bound does not match the verified report")
    coupling = coupling_data(operator)
    schur3 = float(values[2] - weak["estimated_error"] - 1.0e-12)
    g = min(schur3, high["coercivity"]) / (1.0 + coupling["spectral_bound"] / high["coercivity"]) ** 2
    eigvalues, basis = ordinary_low_basis(operator)
    h0 = np.column_stack([operator.H(basis[:, j].reshape(operator.size, operator.m)).ravel() for j in range(2)])
    a0 = basis.T @ h0
    residual = float(np.linalg.norm(h0 - basis @ a0, ord=2))
    orth_error = verify_orthonormal(basis)
    ordering = validate_weyl_ordering(a0, g, residual)
    projected, cross = _derivative_actions(operator, basis)
    lipschitz_zero = float(np.max(np.sqrt(np.sum(np.asarray(_derivative_diagonal(N, M, SHIFT)) ** 2, axis=0))))
    radius, certificate = _max_radius(a0, projected, cross, g, high["slope_range"][1], residual, lipschitz_zero)
    controls = []
    for factor, direction in ((0.0, (0.0, 0.0)), (0.5, (1.0, 0.0)), (1.0, (1.0, 0.0)),
                              (1.0, (-1.0, 0.0)), (1.0, (0.0, 1.0)), (1.0, (0.0, -1.0))):
        shift = np.asarray(SHIFT) + factor * radius * np.asarray(direction)
        shifted = FourierOperator(field, tuple(shift))
        shifted_values, _ = ordinary_low_basis(shifted)
        controls.append({"shift": shift.tolist(), "eigenvalues_first_four": shifted_values.tolist(),
                         "minimum_first_four": float(shifted_values.min())})
    return {"n": N, "m": M, "base_shift": list(SHIFT), "radius_euclidean": radius,
            "safety_slack": SLACK, "ordinary_eigenvalues_first_four": eigvalues.tolist(),
            "operator_reconstruction_relative_error": weak["physical_relative_error"],
            "operator_slope_imaginary_max": weak["imaginary_slope_max"],
            "ordinary_basis_residual": residual, "orthonormality_error": orth_error,
            "weyl_projected_max_eigenvalue": ordering, "third_schur_lower": schur3,
            "full_third_lower_g": g, "high_coercivity": high["coercivity"],
            "coupling": coupling, "projected_derivative_frobenius_norms":[float(np.linalg.norm(x, ord="fro")) for x in projected],
            "cross_derivative_norms": cross, "certificate": certificate,
            "global_lipschitz_at_zero": lipschitz_zero, "curvature_envelope": curvature_envelope(),
            "trimmed_endpoint_additive": TRIMMED_ENDPOINT_BOUND, "shifted_eigsh_controls": controls,
            "prior_n15_window_radius": 2.4531827266974e-4}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--spectrum", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.field) != FIELD_SHA256:
        raise ValueError("input is not the verified corrected N21 field")
    field = np.load(args.field, allow_pickle=False)
    report = {"format":"bressloff-window-refinement-v1", "model_family":"bressloff_orientation_hypercolumn",
              "source_key":"bressloff-2001", "implementation_status":"conditional finite N21 two-mode weak-shift refinement",
              "public_claim_level":"conditional finite N21/M96 sampled-form diagnostic", "rights_status":"generated summary metrics only",
              "calibration_claim_allowed":False, "stability_claim_allowed":False,
              "method":"batched N21 QHP Gram norm; ordinary H eigsh k=4 SA; analytic batched derivatives and 2x2 determinant certificate",
              "input":{"path":"Figure38-120/schur_refinement/corrected-n21-5n.npy","shape":list(field.shape),"sha256":sha256(args.field)},
              "spectrum_source":{"path":"reports/bressloff-schur-refinement.json","sha256_lf":sha256_lf(args.spectrum),"eigenvalue_count":882},
              "control":analyze(field,args.spectrum),
              "limits":["N21/M96 finite WIDER band and confirmed weak shift only","all bounds are conditional floating-point sampled calculations, not a computer-assisted proof","no global stability, stationarity, continuum, or calibration claim"],
              "reproducible_cli":"$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_window_refinement.py --field Figure38-120/schur_refinement/corrected-n21-5n.npy --spectrum reports/bressloff-schur-refinement.json --out reports/bressloff-window-refinement.json"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
