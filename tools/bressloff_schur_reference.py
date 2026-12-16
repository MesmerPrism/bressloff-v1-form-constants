"""Independent dense finite-band Schur reference in physical variables.

Spatial interpolation, Fourier transforms, the response slope and the WIDER
diagonal are assembled explicitly. Only the subsequent cross-check imports
the matrix-free action.
"""
import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.linalg import null_space

from bressloff_angular_defect import physical_local
from bressloff_angular_rate import BIAS, MU, Q, make_diagonal, StreamedOperator
from bressloff_exchange import response
from bressloff_continuum import schedule


SHIFT = (0.009003755154396532, 0.004017676080134898)


def _freq(n):
    return np.rint(np.fft.fftfreq(n) * n).astype(int)


def _fourier(n):
    """Return explicit forward and inverse matrices for norm='forward'."""
    modes = _freq(n)
    coords = np.arange(n)
    one = np.exp(-2j * np.pi * np.outer(modes, coords) / n) / n
    return np.kron(one, one), np.kron(one.conj().T * n, one.conj().T * n)


def interpolation_matrices(n, p):
    """Explicit native-to-p and p-to-native periodic Fourier matrices."""
    modes = _freq(n)
    rows = np.arange(p * p)
    fy, fx = np.divmod(rows, p)
    cols = np.arange(n * n)
    ay, ax = np.divmod(cols, n)
    # Construct by summing retained signed 2-D modes; this is the exact
    # interpolation used by fft2/ifft2 with norm='forward'.
    a = np.zeros((p * p, n * n), complex)
    b = np.zeros((n * n, p * p), complex)
    for ky in modes:
        for kx in modes:
            a += np.exp(2j * np.pi * (fy[:, None] * ky / p + fx[:, None] * kx / p
                                      - ay[None, :] * ky / n - ax[None, :] * kx / n)) / (n * n)
            b += np.exp(2j * np.pi * (ay[:, None] * ky / n + ax[:, None] * kx / n
                                      - fy[None, :] * ky / p - fx[None, :] * kx / p)) / (p * p)
    return a, b


def _connectivity(n, m, q, shift, order, local):
    forward, inverse = _fourier(n)
    diagonal = make_diagonal(n, m, q, shift, order)
    blocks = np.empty((n * n * m, n * n * m), complex)
    blocks.fill(0)
    for s in range(n * n):
        block = np.diag(diagonal.reshape(-1, m)[s]) + local
        lo, hi = s * m, (s + 1) * m
        blocks[lo:hi, lo:hi] = block
    # Fourier transform acts on spatial coordinates independently of angle.
    f = np.kron(forward, np.eye(m))
    g = np.kron(inverse, np.eye(m))
    return g @ blocks @ f


@dataclass
class ReferenceResult:
    field: np.ndarray
    shift: tuple
    slope: np.ndarray
    connectivity: np.ndarray
    hessian: np.ndarray
    retained: np.ndarray
    complement: np.ndarray
    schur: np.ndarray
    mu: float
    stream_j_error: float = float("nan")
    inertia: dict = None
    action_crosscheck_relative: float = float("nan")


def reference(field, shift=SHIFT):
    """Build the dense physical Schur reference for any N-by-N-by-M field."""
    raw = np.asarray(field)
    if (raw.ndim != 3 or raw.shape[0] != raw.shape[1] or raw.shape[0] != 3
            or raw.shape[2] not in (48, 96)):
        raise ValueError("field must have shape (3, 3, 48) or (3, 3, 96)")
    if not np.isrealobj(raw):
        raise ValueError("field must be real")
    field = np.asarray(raw, dtype=float)
    if not np.isfinite(field).all():
        raise ValueError("field must be finite")
    n, _, m = field.shape
    p = 3 * n
    a, b = interpolation_matrices(n, p)
    slope = np.zeros((n * n * m, n * n * m), complex)
    for k in range(m):
        lifted = (a @ field[..., k].ravel()).real
        slope_grid = response(lifted, BIAS)[1]
        spatial = b @ np.diag(slope_grid) @ a
        indices = np.arange(n * n) * m + k
        slope[np.ix_(indices, indices)] = spatial
    local = physical_local(m)
    order = int(schedule(Q, n)["nodes"])
    connectivity = _connectivity(n, m, Q, tuple(shift), order, local)
    hessian = slope - MU * slope @ connectivity @ slope
    theta = np.pi * np.arange(m) / m
    angular = np.sqrt(2.0 / m) * np.column_stack((np.cos(2 * theta), np.sin(2 * theta)))
    retained = np.kron(np.eye(n * n), angular)
    complement = null_space(retained.T.conj())
    high = complement.T.conj() @ hessian @ complement
    schur = (retained.T.conj() @ hessian @ retained
             - retained.T.conj() @ hessian @ complement
             @ np.linalg.solve(high, complement.T.conj() @ hessian @ retained))
    tolerance = 1e-10
    inertia = {
        "tolerance": tolerance,
        "full": _inertia(hessian, tolerance),
        "high": _inertia(high, tolerance),
        "schur": _inertia(schur, tolerance),
    }
    result = ReferenceResult(field, tuple(shift), slope, connectivity, hessian,
                             retained, complement, schur, MU, inertia=inertia)
    if m == 96:
        streamed = StreamedOperator(field, order=order, shift=tuple(shift))
        rng = np.random.default_rng(38120 + n)
        probe = rng.normal(size=field.shape) + 1j * rng.normal(size=field.shape)
        j_reference = MU * connectivity @ slope @ probe.ravel() - probe.ravel()
        result.stream_j_error = float(np.linalg.norm(j_reference - streamed.apply(probe).ravel()) /
                                      np.linalg.norm(streamed.apply(probe).ravel()))
    result.action_crosscheck_relative = _action_crosscheck(field, tuple(shift), schur)
    return result


def _inertia(matrix, tolerance):
    if not _relative(matrix,matrix.T.conj()) < 2e-12:
        raise ArithmeticError("Hermitian check failed before inertia calculation")
    values = np.linalg.eigvalsh((matrix + matrix.T.conj()) / 2.0)
    return {
        "positive": int(np.count_nonzero(values > tolerance)),
        "negative": int(np.count_nonzero(values < -tolerance)),
        "near_zero": int(np.count_nonzero(np.abs(values) <= tolerance)),
        "min_abs_eigenvalue": float(np.min(np.abs(values))),
    }


def _action_crosscheck(field, shift, dense_schur):
    """Cross-check only; the reference construction above stays independent."""
    from bressloff_schur_action import ActualFiniteBand, SchurComplement

    active = SchurComplement(ActualFiniteBand(field, shift=shift), maxiter=300, rtol=1e-12)
    rng = np.random.default_rng(20261216 + field.shape[2])
    errors = []
    for _ in range(2):
        value = rng.normal(size=(3, 3, 2)) + 1j * rng.normal(size=(3, 3, 2))
        expected = dense_schur @ value.ravel()
        actual = active.apply(value).ravel()
        errors.append(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-300))
    return float(max(errors))


def _relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def _control(n, m):
    grid = np.arange(n * n * m, dtype=float).reshape(n, n, m)
    return 0.025 * np.sin(grid / 19.0) + 0.008 * np.cos(grid / 7.0)


def build_report():
    rows = []
    for m in (48, 96):
        field = _control(3, m)
        weak = reference(field, SHIFT)
        zero = reference(field, (0.0, 0.0))
        zero_field = reference(np.zeros_like(field), (0.0, 0.0))
        rows.append({
            "n": 3, "m": m, "weak_shift": list(SHIFT),
            "weak_schur_finite": bool(np.isfinite(weak.schur).all()),
            "weak_shift_hermitian_relative": _relative(weak.schur,weak.schur.T.conj()),
            "weak_shift_inertia": weak.inertia,
            "zero_shift_hermitian_relative": _relative(zero.schur, zero.schur.T.conj()),
            "zero_field_slope_identity_relative": _relative(zero_field.slope, np.eye(9 * m)),
            "zero_field_hessian_identity_minus_mu_D_relative": _relative(
                zero_field.hessian, np.eye(9 * m) - MU * zero_field.connectivity),
            "streamed_j_relative": None if m != 96 else weak.stream_j_error,
            "active_schur_crosscheck_weak_relative": weak.action_crosscheck_relative,
            "active_schur_crosscheck_zero_relative": zero.action_crosscheck_relative,
            "zero_shift_inertia": zero.inertia,
            "complement_dimension": int(weak.complement.shape[1]),
            "wider_aperture_nodes": int(schedule(Q, 3)["nodes"]),
        })
    return {
        "format": "bressloff-schur-reference-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "independent dense physical-variable finite-band Schur reference",
        "public_claim_level": "finite N3 operator verification only",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "method": "explicit exponentials for Fourier/interpolation matrices; 3N response slope; actual shifted WIDER diagonal; H=S-MU*S*D*S=-S*J",
        "retained_space": "pointwise orthonormal cos(2 theta), sin(2 theta)",
        "rows": rows,
        "thresholds": {"zero_field_identity": 2e-11, "zero_shift_hermitian": 2e-11, "streamed_j": 2e-10, "active_schur_crosscheck": 3e-8, "inertia_eigenvalue": 1e-10},
        "limits": ["N3 dense audit only", "no stationary, continuum, calibration, or stability claim", "M96 is included as a finite-grid replay control"],
        "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_schur_reference.py --out reports/bressloff-schur-reference.json",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(build_report(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
