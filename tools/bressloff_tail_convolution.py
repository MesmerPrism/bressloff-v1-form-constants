"""Independent full-linear-convolution audit of the omitted-mode bridge."""

import argparse
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, fftshift
from scipy.signal import fftconvolve

from bressloff_angular_defect import digest, spatial_lift
from bressloff_angular_rate import BIAS, MU, SHIFT
from bressloff_exchange import response
from bressloff_mode_transfer import ROOT, S_MAX, strip


SUPPORTED_N = (243, 279)
M = 96


def grid_side(n):
    if n not in SUPPORTED_N or n % 2 == 0:
        raise ValueError("this audit supports odd N=243 or N=279")
    return 8 * n + 1


def tail_l1_bound(n, p, width, imaginary, s_max=S_MAX):
    """Bound the l1 slope-coefficient tail outside the p-grid tile."""
    if n <= 0 or p <= 2 * (n - 1) or p % 2 == 0 or n % 2 == 0:
        raise ValueError("invalid odd-band geometry")
    if width <= 0 or not 0 <= imaginary < np.pi / 2 or s_max <= 0:
        raise ValueError("invalid strip bound")
    one_minus = -np.expm1(-width)
    return float(4 * s_max / np.cos(imaginary) ** 2
                 * np.exp(-width * (p + 1) / 2)
                 / (one_minus * np.tanh(width / 2)))


def full_centered_convolution(slope, vector):
    """Convolve centered Fourier arrays without circular wraparound."""
    if (slope.ndim != 2 or vector.ndim != 2 or slope.shape[0] != slope.shape[1]
            or vector.shape[0] != vector.shape[1] or slope.shape[0] < vector.shape[0]):
        raise ValueError("expected square slope and vector arrays")
    if slope.shape[0] % 2 == 0 or vector.shape[0] % 2 == 0:
        raise ValueError("centered arrays must have odd side lengths")
    return fftconvolve(slope, vector, mode="full")


def project_high_and_first(convolutions, n):
    """Aggregate high norm and first angular projection from full convolutions."""
    if convolutions.ndim != 3 or convolutions.shape[0] != M:
        raise ValueError("expected one full convolution per orientation")
    side = convolutions.shape[1]
    if convolutions.shape[2] != side or n <= 0 or n % 2 == 0:
        raise ValueError("expected odd square convolution and retained band")
    start = (side - n) // 2
    stop = start + n
    if start < 0 or stop > side:
        raise ValueError("retained square is outside convolution")
    high = convolutions.copy()
    high[:, start:stop, start:stop] = 0
    angles = 2 * np.pi * np.arange(M) / M
    cosine = np.tensordot(np.cos(angles), high, axes=(0, 0))
    sine = np.tensordot(np.sin(angles), high, axes=(0, 0))
    first = np.sqrt((np.vdot(cosine, cosine).real + np.vdot(sine, sine).real) * 2 / M)
    return float(np.sqrt(np.vdot(high, high).real)), float(first)


def stream_full_projection(field, vector, p, n):
    """Stream one orientation convolution while accumulating two projections."""
    if field.shape != (M, n, n) or vector.shape != field.shape:
        raise ValueError("expected one spatial plane per orientation")
    side = p + n - 1
    start = (side - n) // 2
    stop = start + n
    cosine = np.zeros((side, side), complex)
    sine = np.zeros((side, side), complex)
    angles = 2 * np.pi * np.arange(M) / M
    high_squared = 0.
    for angle in range(M):
        slope = fftshift(fft2(response(spatial_lift(field[angle], p), BIAS)[1],
                              norm="forward"))
        convolution = full_centered_convolution(slope, vector[angle])
        convolution[start:stop, start:stop] = 0
        high_squared += np.vdot(convolution, convolution).real
        cosine += np.cos(angles[angle]) * convolution
        sine += np.sin(angles[angle]) * convolution
        del slope, convolution
    first = np.sqrt((np.vdot(cosine, cosine).real + np.vdot(sine, sine).real) * 2 / M)
    return float(np.sqrt(high_squared)), float(first)


def _read_report(stem):
    return json.loads((ROOT / "reports" / f"bressloff-{stem}.json").read_bytes())


def assess(fields, vectors, n):
    p = grid_side(n)
    fields, vectors = Path(fields), Path(vectors)
    field_path, vector_path = fields / f"m96-{n}.npy", vectors / f"tight-{n}.npy"
    transfer_report = _read_report("mode-transfer")
    rate_report = _read_report("rate-budget")
    transfer = next(row for row in transfer_report["rows"] if row["n"] == n)
    omitted = next(row for row in _read_report("omitted-modes")["rows"] if row["n"] == n)
    budget = next(row for row in rate_report["rows"] if row["n"] == n)
    field_hash, vector_hash = digest(field_path), digest(vector_path)
    if field_hash != transfer["field_sha256"] or field_hash != omitted["field_sha256"]:
        raise ValueError("field hash does not match validated reports")
    if vector_hash != omitted["vector_sha256"]:
        raise ValueError("vector hash does not match omitted-modes report")
    if budget["field_sha256"] != field_hash or budget["vector_sha256"] != vector_hash:
        raise ValueError("rate-budget input hashes do not match")
    if transfer_report["shift"] != list(SHIFT) or rate_report["shift"] != list(SHIFT):
        raise ValueError("shift mismatch")
    if rate_report["mu"] != MU or rate_report["bias"] != BIAS:
        raise ValueError("model parameter mismatch")

    field = np.load(field_path, allow_pickle=False)
    vector = np.load(vector_path, allow_pickle=False)
    if field.shape != (n, n, M) or vector.shape != field.shape:
        raise ValueError("unexpected N/M96 input shape")
    if field.dtype != np.float64 or vector.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("non-finite or non-float input")
    if not np.isclose(np.linalg.norm(vector), 1., atol=1e-12, rtol=0.):
        raise ValueError("tight vector is not unit norm")

    widths, imaginaries = [], []
    for angle in range(M):
        _, width, imaginary = strip(field[..., angle])
        widths.append(width)
        imaginaries.append(imaginary)
    width = min(widths)
    imaginary = max(imaginaries)
    if not np.isclose(width, transfer["min_strip_width"], atol=1e-15, rtol=0.):
        raise ValueError("strip width disagrees with validated transfer report")
    if not np.isclose(imaginary, transfer["max_imaginary_bound"], atol=1e-12, rtol=0.):
        raise ValueError("imaginary strip bound disagrees with validated report")

    full_high, full_first = stream_full_projection(field.transpose(2, 0, 1), vector.transpose(2, 0, 1), p, n)
    old_high = float(omitted["high_norm_sampled"])
    old_first = float(omitted["first_norm_sampled"])
    old_error = float(omitted["alias_allowance"])
    new_tail = tail_l1_bound(n, p, width, imaginary)
    new_error = 2 * new_tail
    comparison_allowance = old_error + new_error
    return {
        "format": "bressloff-tail-convolution-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "rights_status": "generated summary metrics only",
        "implementation_status": "independent full linear Fourier convolution bridge",
        "public_claim_level": "conditional numerical diagnostic for one frozen field and shift",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "n": n, "m": M, "p": p, "mu": MU, "bias": BIAS, "shift": list(SHIFT),
        "field": {"path": f"Figure38-115/m96-{n}.npy", "sha256": field_hash},
        "vector": {"path": f"Figure38-116/angular_polish/tight-{n}.npy",
                   "sha256": vector_hash, "norm": float(np.linalg.norm(vector))},
        "strip": {"min_width": width, "max_imaginary_bound": imaginary,
                  "s_max": S_MAX},
        "old_sampled": {"high_norm": old_high, "first_norm": old_first,
                        "tile_allowance": old_error},
        "full_linear": {"high_norm": full_high, "first_norm": full_first,
                        "tail_l1_bound": new_tail,
                        "truncated_grid_alias_allowance": new_error},
        "comparison": {
            "high_absolute_difference": abs(full_high - old_high),
            "first_absolute_difference": abs(full_first - old_first),
            "combined_allowance": comparison_allowance,
            "high_within_combined_allowance": abs(full_high - old_high) <= comparison_allowance,
            "first_within_combined_allowance": abs(full_first - old_first) <= comparison_allowance,
        },
        "scope": f"N{n}; M96; one frozen field, one tight vector and one oblique shift.",
        "limits": [
            "Full convolution uses floating-point FFT coefficients without directed rounding.",
            "The strip tail is an analytic bound, not an interval-arithmetic certificate.",
            "No equilibrium correction, stability, spectral ordering or continuum claim.",
        ],
        "reproducible_cli": "python tools/bressloff_tail_convolution.py --fields Figure38-115 --vectors Figure38-116/angular_polish --out reports/bressloff-tail-convolution.json",
        "next_discriminating_step": "Repeat on another independently generated field/vector pair; directed-rounding or interval bounds remain necessary for a formal certificate.",
    }


def reuse_existing_row(out, fields, vectors, n):
    """Reuse a prior row only when its current source hashes and norm validate."""
    path = Path(out)
    if not path.exists():
        return None
    payload = json.loads(path.read_bytes())
    rows = payload.get("rows")
    if rows is None and payload.get("n") == n:
        rows = [payload]
    if not isinstance(rows, list):
        return None
    row = next((item for item in rows if item.get("n") == n), None)
    if row is None or row.get("p") != grid_side(n):
        return None
    field_path = Path(fields) / f"m96-{n}.npy"
    vector_path = Path(vectors) / f"tight-{n}.npy"
    if digest(field_path) != row.get("field", {}).get("sha256"):
        return None
    if digest(vector_path) != row.get("vector", {}).get("sha256"):
        return None
    vector = np.load(vector_path, allow_pickle=False)
    if vector.shape != (n, n, M) or vector.dtype != np.float64 or not np.isfinite(vector).all():
        return None
    if not np.isclose(np.linalg.norm(vector), 1., atol=1e-12, rtol=0.):
        return None
    row = dict(row)
    row["reused_existing"] = True
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, nargs="+", choices=SUPPORTED_N, default=list(SUPPORTED_N))
    args = parser.parse_args()
    rows = []
    for n in args.n:
        row = reuse_existing_row(args.out, args.fields, args.vectors, n)
        rows.append(row if row is not None else assess(args.fields, args.vectors, n))
    result = {
        "format": "bressloff-tail-convolution-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "rights_status": "generated summary metrics only",
        "implementation_status": "independent full linear convolution bridge",
        "public_claim_level": "conditional numerical diagnostic for frozen fields and shifts",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "rows": rows,
        "scope": "N243 and N279; M96; one frozen field, one tight vector and one oblique shift per grid.",
        "reproducible_cli": "python tools/bressloff_tail_convolution.py --fields Figure38-115 --vectors Figure38-116/angular_polish --out reports/bressloff-tail-convolution.json",
        "limits": [
            "Full convolution uses floating-point FFT coefficients without directed rounding.",
            "The strip tail is an analytic bound, not an interval-arithmetic certificate.",
            "No equilibrium correction, stability, spectral ordering or continuum claim.",
        ],
        "next_discriminating_step": "Repeat on another independently generated field/vector pair; directed-rounding or interval bounds remain necessary for a formal certificate.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"rows": [{"n": row["n"], "p": row["p"], "reused_existing": row.get("reused_existing", False), "comparison": row["comparison"]} for row in rows]}))
