"""Finite sampled weak-shift neighborhood control for the Figure 38 Schur form.

The 1.20 N15/M96 Schur and high-block results are inputs, not recomputed here.
This module only evaluates the implemented WIDER multiplier, its analytic
shift Lipschitz bound, and the block-congruence transfer to the full form.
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

from bressloff_angular_rate import MU, Q, SHIFT, make_diagonal
from bressloff_continuum import schedule
from bressloff_schur_spectrum import FourierOperator, high_bound, periodize_even


N = 15
M = 96
PUBLISHED_FIELD_SHA256 = "7f3e6ba1433be985fcf1759e0e823d1db5b97f03a967708144f7f3e549c5752a"
BASE_SCHUR_MIN = 4.12189354827537e-7
BASE_SCHUR_ERROR = 3.20306485848228e-11
INERTIA_MARGIN = 1.0e-12
COUPLING_FLOAT_MARGIN = 2.0e-14
TRIMMED_ENDPOINT_BOUND = 0.4 * np.exp(-50.0)
CONFIRMED_HIGH_COERCIVITY = 0.07440195608959731
CONFIRMED_SLOPE_RANGE = (0.6411537105203723, 1.000100009985753)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_input(field, shift):
    field = np.asarray(field)
    shift = np.asarray(shift, dtype=float)
    if field.shape != (N, N, M) or not np.isrealobj(field) or not np.isfinite(field).all():
        raise ValueError("expected finite real N15 M96 field")
    if shift.shape != (2,) or not np.isfinite(shift).all():
        raise ValueError("shift must be a finite two-coordinate vector")
    if np.max(np.abs(periodize_even(field) - field)) > 1e-10:
        raise ValueError("field must be inversion-even for the sampled symmetric form")
    return field.astype(float, copy=False), tuple(float(x) for x in shift)


def _quadrature_derivative(n, m, shift):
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
    z = 0.5 * u * u
    fprime = -np.exp(-z) + 9.0 * np.exp(-9.0 * z)
    du_x = Q * co
    du_y = Q * (np.cos(angle) * co + np.sin(angle) * si)
    grad_x = 0.1 * np.sum(weights[None, None, None, :] * fprime * u * du_x[None, None, :, :], axis=3)
    grad_y = 0.1 * np.sum(weights[None, None, None, :] * fprime * u * du_y[None, None, :, :], axis=3)
    return np.sqrt(grad_x * grad_x + grad_y * grad_y)


def curvature_envelope():
    return float(0.2 * 1.5 * Q * Q * (1.0 + 9.0))


def diagonal_lipschitz(n=N, m=M, center=SHIFT, radius=0.0):
    """Uniform Euclidean-shift multiplier bound from the exact Gauss rule.

    The derivative at ``center`` is evaluated with the same nodes and weights
    as the WIDER symbol. The added curvature term is an analytic envelope for
    the second shift derivative, so the result covers the Euclidean ball of
    the supplied radius.
    """
    center = np.asarray(center, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all() or radius < 0:
        raise ValueError("invalid center or radius")
    derivative = float(np.max(_quadrature_derivative(n, m, tuple(center))))
    return derivative + curvature_envelope() * float(radius)


def exact_diagonal_delta(n, m, left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if (left.shape != (2,) or right.shape != (2,) or
            not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError("shifts must have two coordinates")
    order = int(schedule(Q, n)["nodes"])
    raw = float(np.max(np.abs(make_diagonal(n, m, Q, tuple(right), order) -
                            make_diagonal(n, m, Q, tuple(left), order))))
    return raw + TRIMMED_ENDPOINT_BOUND


def centered_derivative_probe(n, m, center=SHIFT, step=1.0e-7):
    center = np.asarray(center, dtype=float)
    order = int(schedule(Q, n)["nodes"])
    values = []
    for axis in range(2):
        direction = np.zeros(2)
        direction[axis] = step
        plus = make_diagonal(n, m, Q, tuple(center + direction), order)
        minus = make_diagonal(n, m, Q, tuple(center - direction), order)
        values.append(float(np.max(np.abs((plus - minus) / (2.0 * step)))))
    return {"step": step, "axis_maxima": values, "max": max(values)}


def coupling_data(field, shift=SHIFT):
    """Build the explicit B=QHP matrix and use its Gram matrix for ||B||."""
    field, shift = validate_input(field, shift)
    operator = FourierOperator(field, shift)
    basis = operator.basis
    rows = operator.size * operator.m
    columns = operator.size * basis.shape[1]
    matrix = np.empty((rows, columns), dtype=float)
    for column in range(columns):
        value = np.zeros((operator.size, operator.m), dtype=float)
        value[column // basis.shape[1]] = basis[:, column % basis.shape[1]]
        image = operator.H(value)
        low = (image @ basis) @ basis.T
        matrix[:, column] = (image - low).ravel()
    gram = matrix.T @ matrix
    eigenvalues = np.linalg.eigvalsh(gram)
    spectral_norm = float(np.sqrt(max(eigenvalues[-1], 0.0)))
    frobenius_squared = float(np.sum(matrix * matrix))
    trace_gram = float(np.trace(gram))
    crosscheck_error = abs(frobenius_squared - trace_gram) / max(frobenius_squared, 1e-300)
    return {
        "matrix_shape": [rows, columns],
        "spectral_norm": spectral_norm,
        "spectral_bound": float(spectral_norm * (1.0 + COUPLING_FLOAT_MARGIN)),
        "gram_min_eigenvalue": float(eigenvalues[0]),
        "gram_max_eigenvalue": float(eigenvalues[-1]),
        "frobenius_norm": float(np.sqrt(frobenius_squared)),
        "frobenius_squared": frobenius_squared,
        "gram_trace": trace_gram,
        "frobenius_crosscheck_error": float(crosscheck_error),
        "bound_qualification": "explicit Gram eigensolve with relative floating-point margin only",
    }


def validate_confirmed_bounds(shift, slope_range, high_coercivity, schur_min, schur_error):
    if not np.allclose(shift, SHIFT, rtol=0.0, atol=1e-14):
        raise ValueError("supplied spectrum uses an unconfirmed base shift")
    if not np.allclose(slope_range, CONFIRMED_SLOPE_RANGE, rtol=1e-10, atol=1e-12):
        raise ValueError("supplied N15 slope range does not match the confirmed spectrum")
    if not np.isclose(high_coercivity, CONFIRMED_HIGH_COERCIVITY, rtol=1e-10, atol=1e-12):
        raise ValueError("supplied high-block bound does not match the confirmed spectrum")
    if (not np.isclose(schur_min, BASE_SCHUR_MIN, rtol=1e-10, atol=1e-14) or
            not np.isclose(schur_error, BASE_SCHUR_ERROR, rtol=1e-10, atol=1e-14)):
        raise ValueError("supplied Schur eigenvalue bound does not match the confirmed report")


def block_congruence_lower(schur_lower, high_lower, coupling_bound, high_inverse_lower):
    """Lower bound from H=L*diag(Schur,C)L with ||L^-1|| <= 1+||C^-1B*||."""
    if min(schur_lower, high_lower, high_inverse_lower) <= 0 or coupling_bound < 0:
        raise ValueError("block bounds must be positive")
    inverse_factor = 1.0 + coupling_bound / high_inverse_lower
    return min(schur_lower, high_lower) / (inverse_factor * inverse_factor)


def _radius_from_linear_bound(full_lower, linear, quadratic):
    if full_lower <= 0 or linear < 0 or quadratic < 0:
        return 0.0
    if quadratic == 0:
        return 0.5 * float(full_lower / linear)
    root = (-linear + np.sqrt(linear * linear + 4.0 * quadratic * full_lower)) / (2.0 * quadratic)
    return 0.5 * float(root)


def analyze(field, center=SHIFT, source_sha256=None):
    field, center = validate_input(field, center)
    if np.linalg.norm(np.asarray(center) - np.asarray(SHIFT)) > 1e-14:
        raise ValueError("only the confirmed weak Bloch shift is an accepted base point")
    if source_sha256 is not None and source_sha256 != PUBLISHED_FIELD_SHA256:
        raise ValueError("field hash does not match the confirmed 1.20 input")
    operator = FourierOperator(field, center)
    high_data = high_bound(operator)
    validate_confirmed_bounds(center, high_data["slope_range"], high_data["coercivity"],
                              BASE_SCHUR_MIN, BASE_SCHUR_ERROR)
    coupling = coupling_data(field, center)
    coupling_bound = coupling["spectral_bound"]
    schur_lower = BASE_SCHUR_MIN - BASE_SCHUR_ERROR - INERTIA_MARGIN
    full_lower = block_congruence_lower(schur_lower, high_data["coercivity"],
                                        coupling_bound, high_data["coercivity"])
    lipschitz_zero = diagonal_lipschitz(N, M, center, 0.0)
    derivative_probe = centered_derivative_probe(N, M, center)
    curvature = curvature_envelope()
    perturbation_coefficient = MU * high_data["slope_range"][1] ** 2
    endpoint_term = perturbation_coefficient * TRIMMED_ENDPOINT_BOUND
    radius = _radius_from_linear_bound(full_lower - endpoint_term,
                                       perturbation_coefficient * lipschitz_zero,
                                       perturbation_coefficient * curvature)
    eta = endpoint_term + perturbation_coefficient * radius * diagonal_lipschitz(N, M, center, radius)
    shifts = [np.asarray(center) + radius * np.array(v) for v in
              ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
               (2.0 ** -0.5, 2.0 ** -0.5), (-2.0 ** -0.5, -2.0 ** -0.5))]
    actual = []
    for shift in shifts:
        candidate = tuple(float(x) for x in shift)
        delta = exact_diagonal_delta(N, M, center, candidate)
        candidate_high = high_bound(FourierOperator(field, candidate))["coercivity"]
        actual.append({"shift": list(candidate), "distance": float(np.linalg.norm(shift - center)),
                       "exact_diagonal_delta": delta,
                       "continuous_lipschitz_bound": diagonal_lipschitz(N, M, center, radius) *
                       float(np.linalg.norm(shift - center)),
                       "trimmed_endpoint_additive": TRIMMED_ENDPOINT_BOUND,
                       "lipschitz_bound": diagonal_lipschitz(N, M, center, radius) *
                       float(np.linalg.norm(shift - center)) + TRIMMED_ENDPOINT_BOUND,
                       "high_bound": candidate_high})
    return {
        "n": N, "m": M, "base_shift": list(center), "radius_euclidean": radius,
        "source_sha256": source_sha256,
        "source_expected_sha256": PUBLISHED_FIELD_SHA256,
        "slope_range": high_data["slope_range"],
        "high_base_coercivity": high_data["coercivity"],
        "high_uniform_lower_bound": high_data["coercivity"] - eta,
        "schur_base_lower_after_report_error": schur_lower,
        "coupling": coupling,
        "coupling_bound": coupling_bound,
        "congruence_inverse_factor_bound": 1.0 + coupling_bound / high_data["coercivity"],
        "full_base_lower_bound": full_lower,
        "uniform_h_perturbation_bound": eta,
        "uniform_full_lower_bound": full_lower - eta,
        "diagonal_lipschitz_at_center": lipschitz_zero,
        "independent_centered_derivative_probe": derivative_probe,
        "diagonal_lipschitz_curvature_envelope": curvature,
        "trimmed_endpoint_additive": TRIMMED_ENDPOINT_BOUND,
        "uniform_diagonal_difference_bound": radius * diagonal_lipschitz(N, M, center, radius) + TRIMMED_ENDPOINT_BOUND,
        "shift_metric": "Euclidean norm of the two native WIDER shift coordinates",
        "actual_boundary_controls": actual,
        "numerical_acceptance": {
            "schur_source": "1.20 bressloff-schur-spectrum report, weak minimum minus estimated solve error and 1e-12 margin",
            "coupling_source": "explicit B=QHP, all columns, largest eigenvalue of B.T@B; relative floating-point margin only",
            "hessian_source": "0.2*1.5*Q^2*(1+9) continuous envelope plus 0.4*exp(-50) two-endpoint trim bound",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    digest = sha256(args.field)
    if digest != PUBLISHED_FIELD_SHA256:
        raise ValueError("input is not the confirmed 1.20 corrected N15/M96 5N field")
    field = np.load(args.field, allow_pickle=False)
    report = {
        "format": "bressloff-schur-patch-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "conditional finite sampled weak-shift neighborhood control",
        "public_claim_level": "conditional finite N15/M96 sampled-form diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "method": "exact implemented WIDER quadrature shift derivative plus block-congruence full-form transfer",
        "confirmed_1_20_evidence": {
            "report": "reports/bressloff-schur-spectrum.json",
            "field_hash": PUBLISHED_FIELD_SHA256,
            "weak_schur_minimum": BASE_SCHUR_MIN,
            "weak_schur_estimated_error": BASE_SCHUR_ERROR,
        },
        "input": {"path": "Figure38-120/schur_spectrum/corrected-n15-5n.npy",
                  "shape": list(field.shape), "sha256": digest},
        "control": analyze(field, source_sha256=digest),
        "limits": ["N15/M96 sampled field and finite WIDER band only",
                   "base Schur positivity is inherited from the confirmed 1.20 report with a numerical error margin",
                   "coupling factor uses explicit finite B=QHP Gram eigenspectrum with a floating-point margin",
                   "no global stability, stationary, or continuum claim"],
        "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_schur_patch.py --field Figure38-120/schur_spectrum/corrected-n15-5n.npy --out reports/bressloff-schur-patch.json",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
