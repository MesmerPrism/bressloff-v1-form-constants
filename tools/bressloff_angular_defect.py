"""Measure angular quadrature defects of the archived WIDER stationary fields.

This is a fixed-field diagnostic.  It never corrects a field or computes a
growth rate.  The response is evaluated on the 3N grid while orientation
samples are streamed one at a time, so the retained spatial Fourier band is
the only persistent operator-sized array.
"""
import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.signal import resample
from scipy.special import roots_legendre

from bressloff_emergence import wave
from bressloff_exchange import response


ARCHIVE_SHA256 = "02f2e2023bad290866121a4016abe1ab3a4ad2259a0d3f511b77783782a994fe"
SOURCE_SHA256 = "c4d0ba00c0dd0a397744ccbd5380c078e4bd5a84b31d100df2f8fdc7feb62129"
def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def axial_interpolate(u, m):
    """Periodic axial interpolation, explicitly splitting a real Nyquist bin."""
    old = u.shape[-1]
    if old % 2 or m < old or m % 2:
        raise ValueError("Only even axial grids with refinement are supported")
    coeff = np.fft.fft(u, axis=-1) / old
    out = np.zeros(u.shape[:-1] + (m,), dtype=complex)
    half = old // 2
    out[..., :half] = coeff[..., :half]
    out[..., -half + 1:] = coeff[..., -half + 1:]
    # The old real Nyquist coefficient represents both +old/2 and -old/2.
    out[..., half] += coeff[..., half] / 2
    out[..., m - half] += coeff[..., half] / 2
    return (np.fft.ifft(out * m, axis=-1).real).astype(float, copy=False)


def spatial_lift(u, p):
    """Periodic real spatial interpolation to the oversampled response grid."""
    return resample(resample(u, p, axis=0), p, axis=1)


def physical_local(m):
    """Finite axial local operator, normalized by the first harmonic."""
    p = np.fft.fftfreq(m) * m
    nodes, weights = np.polynomial.legendre.leggauss(192)
    phi = nodes * np.pi / 2
    harmonic = np.cos(np.outer(2 * p, phi)) @ (
        weights * (np.exp(-.5 * (phi / np.deg2rad(20.)) ** 2) / np.deg2rad(20.)
                   - np.exp(-.5 * (phi / np.deg2rad(60.)) ** 2) / np.deg2rad(60.)))
    normalized = harmonic / harmonic[1]
    return np.fft.ifft(normalized).real[(np.arange(m)[:, None] - np.arange(m)) % m]


def wider_symbol(n, m, q, order):
    """WIDER.symbol on signed i and nonnegative j, streamed in small chunks."""
    nodes, weights = roots_legendre(order)
    angles = nodes * np.pi / 3
    phi = np.pi * (np.arange(m)[:, None] / m + nodes / 3)
    co, si = np.cos(phi), np.sin(phi)
    periodic = np.concatenate((angles - np.pi, angles, angles + np.pi))
    ix = np.rint(np.fft.fftfreq(n) * n).astype(int)
    iy = np.arange(n // 2 + 1)
    x, y = wave(dict(angle=120, critical_q=q, scale=1., cells=1),
                ix[:, None], iy[None, :])
    x, y = np.broadcast_arrays(x, y)
    x, y = x.ravel(), y.ravel()
    result = np.zeros((x.size, m), dtype=float)
    for start in range(0, x.size, 64):
        a, b = x[start:start + 64], y[start:start + 64]
        radius = np.hypot(a, b)[:, None]
        half = np.arcsin(10 / np.maximum(radius, 10))
        delta = np.arctan2(b, a)[:, None] - np.pi * np.arange(m)[None, :] / m
        center = delta % np.pi - np.pi / 2
        left = np.searchsorted(periodic, center - half - 1e-12)
        right = np.searchsorted(periodic, center + half + 1e-12)
        all_nodes = radius <= 10
        left[all_nodes.repeat(m, axis=1)] = order
        right[all_nodes.repeat(m, axis=1)] = 2 * order
        count = (right - left).ravel()
        end = np.cumsum(count)
        if not len(end) or end[-1] == 0:
            continue
        offsets = end - count
        selected = np.repeat(np.arange(len(count)), count)
        node = (np.arange(len(selected)) + (left.ravel() - offsets)[selected]) % order
        channel = selected % m
        point = selected // m
        d = .5 * (a[point] * co[channel, node] + b[point] * si[channel, node]) ** 2
        terms = weights[node] * (np.exp(-d) - np.exp(-9 * d))
        target = result[start:start + len(a)].reshape(-1)
        target[count > 0] = .1 * np.add.reduceat(terms, offsets[count > 0])
    return result.reshape(n, n // 2 + 1, m)


def signed_symbol(half, n):
    """Rebuild the signed band using inversion symmetry, as in full_symbol."""
    freq = np.rint(np.fft.fftfreq(n) * n).astype(int)
    rows = np.arange(n)
    result = np.empty((n, n, half.shape[-1]), dtype=float)
    for col, value in enumerate(freq):
        result[:, col] = half[rows if value >= 0 else (-freq) % n, abs(value)]
    return result


def retained_fft(x, n):
    """Return the signed n-by-n band from a real p-by-p Fourier transform."""
    z = fft2(x, axes=(0, 1), norm="forward")
    freq = np.rint(np.fft.fftfreq(n) * n).astype(int)
    return z[np.ix_(freq % z.shape[0], freq % z.shape[1])]


def evaluate(u, n, q, mu, bias, order):
    """Evaluate the fixed-field residual at an m-node angular resolution."""
    if u.shape != (n, n, 48):
        raise ValueError(f"Expected {(n, n, 48)}, got {u.shape}")
    m = 96
    v = axial_interpolate(u, m)
    p = 3 * n
    local96 = physical_local(m)
    local48 = physical_local(48)
    diagonal_half = wider_symbol(n, m, q, order)
    diagonal96 = signed_symbol(diagonal_half, n)
    diagonal48 = diagonal96[..., ::2]
    response_band = np.empty((n, n, m), dtype=complex)
    for k in range(m):
        # Do not retain the 3N x 3N x m lift: one orientation is sufficient.
        lifted_k = spatial_lift(v[..., k], p)
        f = response(lifted_k, bias)[0]
        response_band[..., k] = retained_fft(f, n)
        del lifted_k, f
    filtered96 = response_band * diagonal96 + response_band @ local96
    rhs96 = mu * ifft2(filtered96, axes=(0, 1), norm="forward").real - v
    coarse_band = response_band[..., ::2]
    filtered48 = coarse_band * diagonal48 + coarse_band @ local48
    rhs48 = mu * ifft2(filtered48, axes=(0, 1), norm="forward").real - u
    tail = np.fft.fft(rhs96, axis=-1) / m
    tail_mask = np.abs(np.rint(np.fft.fftfreq(m) * m)) > 24
    freq = np.rint(np.fft.fftfreq(n) * n)
    phase = np.exp(-2j * np.pi * (freq[:, None] + freq[None, :]) / n)
    translated_fft = fft2(np.roll(np.roll(v, 1, axis=0), 1, axis=1), axes=(0, 1), norm="forward")
    phase_error = float(np.max(np.abs(translated_fft - fft2(v, axes=(0, 1), norm="forward") * phase[..., None])))
    inverse_rows = (-freq).astype(int) % n
    symbol_inversion = diagonal96[np.ix_(inverse_rows, inverse_rows)]
    return dict(m=96, residual_max=float(np.max(np.abs(rhs96))),
                residual_rms=float(np.sqrt(np.mean(rhs96 * rhs96))),
                baseline_48_max=float(np.max(np.abs(rhs48))),
                baseline_48_rms=float(np.sqrt(np.mean(rhs48 * rhs48))),
                coarse_rms=float(np.sqrt(np.mean(rhs96[..., ::2] ** 2))),
                interlaced_rms=float(np.sqrt(np.mean(rhs96[..., 1::2] ** 2))),
                angular_tail_rms=float(np.sqrt(np.mean(np.abs(tail[..., tail_mask]) ** 2))),
                field_rms=float(np.sqrt(np.mean(v * v))),
                interpolation_coarse_max=float(np.max(np.abs(v[..., ::2] - u))),
                symbol_inversion_max=float(np.max(np.abs(diagonal96 - symbol_inversion))),
                translation_phase_error=phase_error,
                units=dict(q=q, gain=mu, bias=bias, response_grid=p))


def load_fields(source, work):
    if source.is_file():
        if digest(source) != ARCHIVE_SHA256:
            raise ValueError("Only the archived hashed WIDER fields are accepted")
        with zipfile.ZipFile(source) as archive:
            archive.extractall(work)
    else:
        work = source
    fields = {}
    for n in (243, 279):
        meta = json.loads((work / f"corrected-{n}.json").read_bytes())
        path = work / f"corrected-{n}.npy"
        if meta["source_sha256"] != SOURCE_SHA256 or digest(path) != meta["sha256"]:
            raise ValueError(f"Archived hash mismatch for n={n}")
        fields[n] = (np.load(path, allow_pickle=False), meta)
    return fields


def report(source, ns=(243, 279)):
    with tempfile.TemporaryDirectory(prefix="bressloff-angular-defect-") as temp:
        fields = load_fields(source, Path(temp))
        rows = []
        for n in ns:
            u, meta = fields[n]
            measurement = evaluate(u, n, meta["q"], meta["mu"], .01, meta["schedule"]["nodes"])
            rows.append(dict(n=n, source_sha256=meta["sha256"], q=meta["q"], mu=meta["mu"],
                             wider_aperture_nodes=meta["schedule"]["nodes"], measurement=measurement,
                             archived_stationary_residual=meta["field"]["residual"]))
        return dict(format="bressloff-angular-defect-v1", model_family="bressloff_orientation_hypercolumn",
                    source_key="bressloff-2001", implementation_status="fixed-field angular discretization diagnostic",
                    public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                    calibration_claim_allowed=False, stationary_solve_performed=False, stability_claim_allowed=False,
                    archive_sha256=ARCHIVE_SHA256, source_field_sha256=SOURCE_SHA256, orientation_baseline=48,
                    orientations=[48, 96], response_grid="3N oversampled nonlinear response",
                    residual="mu times projected local-plus-WIDER-lateral response minus interpolated field",
                    rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fields", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--n", type=int, nargs="+", default=[243, 279], choices=[243, 279])
    args = cli.parse_args()
    result = report(args.fields, tuple(args.n))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
