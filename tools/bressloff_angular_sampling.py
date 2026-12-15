"""Streamed fixed-field 96-orientation aliasing and translation diagnostics."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, ifft2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bressloff_angular_defect import physical_local, retained_fft, signed_symbol, spatial_lift, wider_symbol
from bressloff_exchange import response

N = 243
M = 96
Q = 1.0036017573926368
MU = 0.9953930048807454
BIAS = 0.01
WIDER_ORDER = 2273
EXPECTED_SHAPE = (N, N, M)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_field(path):
    """Load only a stable, real, finite n,n,96 NPY field and return its hash."""
    path = Path(path)
    before = path.stat()
    digest_before = sha256(path)
    field = np.load(path, allow_pickle=False)
    after = path.stat()
    digest_after = sha256(path)
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("field changed while being read")
    if digest_before != digest_after:
        raise ValueError("field hash changed while being read")
    if field.shape != EXPECTED_SHAPE:
        raise ValueError(f"expected {EXPECTED_SHAPE}, got {field.shape}")
    if np.iscomplexobj(field) or not np.isfinite(field).all():
        raise ValueError("field must be finite and real")
    return np.asarray(field, dtype=float), digest_after


def _translation(field):
    """Periodic x+y derivative, with the same signed Fourier convention."""
    freq = np.rint(np.fft.fftfreq(N) * N)
    spectrum = fft2(field, axes=(0, 1), norm="forward")
    derivative = ifft2(2j * np.pi * (freq[:, None, None] + freq[None, :, None]) * spectrum,
                       axes=(0, 1), norm="forward").real
    return derivative


def _metrics(residual, field_rms):
    rms = float(np.sqrt(np.mean(residual * residual)))
    maximum = float(np.max(np.abs(residual)))
    return {"rms": rms, "max": maximum,
            "rms_normalized": rms / field_rms,
            "max_normalized": maximum / field_rms}


def evaluate(field, response_grid, derivative=None):
    """Evaluate F(u), and optionally J(u)Jt, while streaming orientation planes."""
    if field.shape != EXPECTED_SHAPE:
        raise ValueError(f"expected {EXPECTED_SHAPE}, got {field.shape}")
    p = response_grid * N
    diagonal = signed_symbol(wider_symbol(N, M, Q, WIDER_ORDER), N)
    local = physical_local(M)
    response_band = np.empty((N, N, M), dtype=complex)
    tangent_band = np.empty_like(response_band) if derivative is not None else None
    for k in range(M):
        lifted = spatial_lift(field[..., k], p)
        value, slope = response(lifted, BIAS)
        response_band[..., k] = retained_fft(value, N)
        if derivative is not None:
            tangent_lifted = spatial_lift(derivative[..., k], p)
            tangent_band[..., k] = retained_fft(slope * tangent_lifted, N)
            del tangent_lifted
        del lifted, value, slope
    filtered = response_band * diagonal + response_band @ local
    residual = MU * ifft2(filtered, axes=(0, 1), norm="forward").real - field
    field_rms = float(np.sqrt(np.mean(field * field)))
    result = {"response_grid_factor": response_grid, "response_grid": p,
              "residual": _metrics(residual, field_rms),
              "field_rms": field_rms}
    if derivative is not None:
        tangent_filtered = tangent_band * diagonal + tangent_band @ local
        jacobian_tangent = MU * ifft2(tangent_filtered, axes=(0, 1), norm="forward").real - derivative
        result["translation_jacobian"] = _metrics(jacobian_tangent, field_rms)
        result["translation_norm"] = float(np.sqrt(np.mean(derivative * derivative)))
        del tangent_filtered, jacobian_tangent, tangent_band
    del filtered, residual, response_band, diagonal, local
    return result


def report(path):
    """Build the JSON-safe report for one actual frozen N243 field."""
    field, digest = load_field(path)
    derivative = _translation(field)
    rows = [evaluate(field, factor, derivative) for factor in (3, 5)]
    residual_3n, residual_5n = rows[0]["residual"], rows[1]["residual"]
    tangent_3n, tangent_5n = rows[0]["translation_jacobian"], rows[1]["translation_jacobian"]
    return {
        "format": "bressloff-angular-sampling-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "streamed fixed-field aliasing and translation defect check",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stationary_solve_performed": False,
        "stability_claim_allowed": False,
        "n": N, "m": M, "q": Q, "mu": MU, "bias": BIAS,
        "wider_aperture_nodes": WIDER_ORDER,
        "field_path_label": "Figure38-115/m96-243.npy",
        "field_sha256": digest,
        "field_shape": list(field.shape),
        "residual_definition": "mu*K(response(u)) - u; each nonlinear response plane is independently FFT projected",
        "normalization": "RMS and max divided by RMS of the frozen field; translation Jacobian uses the same denominator",
        "translation_definition": "J(u) applied to periodic x+y derivative Jt = d(u(x+t,y+t))/dt at t=0",
        "rows": rows,
        "five_n_minus_three_n": {
            "residual_rms_absolute": residual_5n["rms"] - residual_3n["rms"],
            "residual_rms_relative_to_3n": residual_5n["rms"] / residual_3n["rms"] - 1.0,
            "residual_max_absolute": residual_5n["max"] - residual_3n["max"],
            "translation_jacobian_rms_absolute": tangent_5n["rms"] - tangent_3n["rms"],
            "translation_jacobian_rms_relative_to_3n": tangent_5n["rms"] / tangent_3n["rms"] - 1.0,
            "translation_jacobian_max_absolute": tangent_5n["max"] - tangent_3n["max"],
        },
        "unresolved_limit": "This is a finite frozen-field aliasing/Jt diagnostic; it does not solve, test Bloch modes, or establish angular or continuum convergence.",
        "next_discriminating_step": "Repeat the same hash-checked streamed comparison on an independently saved corrected field or evaluate nonzero-shift linear defects.",
        "replay": "python tools/bressloff_angular_sampling.py --field Figure38-115/m96-243.npy --out replay/angular-sampling.json",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--field", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    output = args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes((json.dumps(report(args.field), indent=2, allow_nan=False) + "\n").encode())
