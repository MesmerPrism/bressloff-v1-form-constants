"""Frequency-dependent, candidate-vector Schur diagnostics for WIDER fields.

This is a finite-field calculation in the response metric C=M^{-1}-mu*D.
It streams the nonlinear slope and never assembles a dense spatial operator.
The high-block bound is frequency dependent: the continuous-aperture tail
bound is evaluated at each Fourier radius, with the archived quadrature error
added outward.  Bounds apply to selected projections in a finite band.
"""
import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.signal import resample
import tempfile

import bressloff_angular_defect as angular
from scipy.linalg import eigvalsh
import bressloff_wider as wider
from bressloff_exchange import response
from bressloff_emergence import wave

SHIFT = (0.009003755154396532, 0.004017676080134898)
MU = 0.9953930048807454
BIAS = 0.01
CUTOFF = 99
FIELDS = (243, 279)
ARCHIVE_SHA256 = "02f2e2023bad290866121a4016abe1ab3a4ad2259a0d3f511b77783782a994fe"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_fields(source, work):
    if not source.exists():
        raise ValueError("field source does not exist")
    if source.is_file():
        if digest(source) != ARCHIVE_SHA256:
            raise ValueError("only the hash-verified WIDER archive is accepted")
        with zipfile.ZipFile(source) as archive:
            archive.extractall(work)
    else:
        work = source
    rows = {}
    for n in FIELDS:
        meta = json.loads((work / f"corrected-{n}.json").read_text())
        path = work / f"corrected-{n}.npy"
        if digest(path) != meta["sha256"]:
            raise ValueError(f"field hash mismatch at N={n}")
        field = np.load(path, allow_pickle=False)
        if field.shape != (n, n, 48) or not np.isfinite(field).all():
            raise ValueError(f"unexpected field shape at N={n}: {field.shape}")
        rows[n] = (field, meta, digest(path))
    return rows


def slope_band(field, value, p):
    out = np.empty_like(value, dtype=complex)
    for k in range(48):
        base = resample(resample(field[..., k], p, axis=0), p, axis=1)
        lifted = resample(resample(value[..., k], p, axis=0), p, axis=1)
        slope = response(base, BIAS)[1]
        out[..., k] = angular.retained_fft(slope * lifted, field.shape[0])
    return out


def derivative(field, axis):
    freq = np.rint(np.fft.fftfreq(field.shape[axis]) * field.shape[axis])
    multiplier = freq[:, None, None] if axis == 0 else freq[None, :, None]
    return ifft2(1j * multiplier * fft2(field, axes=(0, 1), norm="forward"),
                 axes=(0, 1), norm="forward").real


def radius_grid(n, q, shift):
    ix = np.rint(np.fft.fftfreq(n) * n)
    x, y = wave(dict(angle=120, critical_q=q, scale=1., cells=1),
                ix[:, None] + shift[0], ix[None, :] + shift[1])
    return np.hypot(x, y)


def high_majorant(n, q, schedule_error, cutoff=CUTOFF):
    """Return gamma(k) from the continuous aperture tail at each radius."""
    local = angular.physical_local(48)
    local_max = float(np.linalg.eigvalsh(local)[-1])
    radii = radius_grid(n, q, SHIFT)
    gamma = np.full((n, n), np.nan)
    k = np.abs(np.rint(np.fft.fftfreq(n) * n))
    high = (k[:, None] > cutoff) | (k[None, :] > cutoff)
    r = radii[high]
    if r.min() <= 8 or local_max > 1.00000001 or schedule_error < 0:
        raise ValueError("tail or local bound invalid")
    tau = .2*np.sqrt(2/np.pi)/np.sqrt(r*r-64) + .3*np.exp(-32)
    gamma[high] = 1 - BIAS**2 - MU*(1.00000001 + tau + schedule_error + .2*np.exp(-50))
    if gamma[high].min() <= 0:
        raise ValueError("insufficient high margin")
    return gamma, radii


def compression(z, cz, gaps):
    """Columns are trial vectors and exact actions. NaN gaps denote low coordinates."""
    low = np.isnan(gaps)
    g = gaps[~low]
    if not len(g) or not np.isfinite(g).all() or g.min() <= 0:
        raise ValueError("invalid high gaps")
    zl, ch = z[low], cz[~low]
    gram = zl.conj().T @ zl
    energy = z.conj().T @ cz
    skew = float(np.linalg.norm(energy-energy.conj().T)/np.linalg.norm(gram))
    if skew > 1.e-11:
        raise ValueError("non-Hermitian trial action")
    energy = (energy + energy.conj().T)*.5
    weighted = ch.conj().T @ (ch / g[:, None])
    scalar = (ch.conj().T @ ch) / g.min()
    def spectrum(matrix):
        return eigvalsh(matrix, gram).tolist()
    return dict(dimension=z.shape[1], relative_skew=skew, gram_condition=float(np.linalg.cond(gram)),
                lower=spectrum(energy-weighted), upper=spectrum(energy),
                scalar_lower=spectrum(energy-scalar), max_cost=spectrum(weighted)[-1],
                scalar_max_cost=spectrum(scalar)[-1])


def evaluate(field, meta, sha):
    n = len(field)
    q = meta["q"]
    schedule = meta["schedule"]
    gamma, radii = high_majorant(n, q, schedule["bound"])
    high = np.isfinite(gamma)
    ix = np.rint(np.fft.fftfreq(n)*n)
    h = SimpleNamespace(m=48, c=dict(angle=120, critical_q=q, scale=1., cells=1))
    diag = wider.symbol(h, ix, ix, SHIFT, schedule["nodes"])
    local = angular.physical_local(48)
    gaps = np.repeat(gamma.ravel(), 48)

    def column(t):
        z = slope_band(field, t, 3*n)
        cz = fft2(t, axes=(0, 1), norm="forward") - MU*(z*diag + z @ local)
        return z.reshape(-1, 1), cz.reshape(-1, 1)

    cosine = compression(*column(np.broadcast_to(np.cos(2*np.pi*np.arange(48)/48), field.shape)), gaps)
    x, cx = column(derivative(field, 0))
    y, cy = column(derivative(field, 1))
    plane = compression(np.hstack((x, y)), np.hstack((cx, cy)), gaps)
    return dict(n=n, field_sha256=sha, q=q, schedule=schedule, p=3*n,
                radius_min_high=float(radii[high].min()), radius_max_high=float(radii[high].max()),
                gamma_min=float(gamma[high].min()), gamma_max=float(gamma[high].max()),
                constant_cosine=cosine, translation_plane=plane)


def run(source):
    with tempfile.TemporaryDirectory(prefix="bressloff-schur-modes-") as td:
        rows = [evaluate(*inputs) for inputs in load_fields(source, Path(td)).values()]
    return dict(format="bressloff-schur-modes-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", rights_status="generated summary metrics only",
                calibration_claim_allowed=False, stability_claim_allowed=False,
                public_claim_level="conditional finite-field operator diagnostic",
                implementation_status="frequency-weighted high completion on projected trial spaces",
                response_metric="C=S^-1-mu*D", orientation_count=48, low_cutoff=CUTOFF,
                shift=list(SHIFT), mu=MU, bias=BIAS, archive_sha256=ARCHIVE_SHA256, rows=rows,
                scope="Finite 3N compressed slope at one shift. Floating point, no interval rounding.",
                next_step="Control the complementary low space and cross terms.",
                reproducible_cli="python tools/bressloff_schur_modes.py --fields Figure38-wider-fields.zip --out replay/schur-modes.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = run(args.fields)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__": main()
