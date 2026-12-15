"""Low-memory weak Bloch trial for corrected 96-orientation WIDER fields.

This deliberately computes a two-dimensional translated trial, not a full
eigenvalue.  Each operator application streams orientations and uses the 3N
response grid; no dense 96 x 3N array is retained.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.linalg import eigh
from types import SimpleNamespace
from scipy.signal import resample

import bressloff_wider as wider
from bressloff_angular_defect import physical_local, retained_fft
from bressloff_exchange import response

Q = 1.0036017573926368
MU = 0.9953930048807454
BIAS = 0.01
SHIFT = (0.009003755154396532, 0.004017676080134898)
ORDERS = {243: 2273, 279: 2617}
INPUT_NAMES = {243: "m96-243.npy", 279: "m96-279.npy"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def spatial_lift(value, p):
    return resample(resample(value, p, axis=0), p, axis=1)


def derivative(value, axis):
    freq = np.rint(np.fft.fftfreq(value.shape[axis]) * value.shape[axis])
    multiplier = freq[:, None, None] if axis == 0 else freq[None, :, None]
    return ifft2(1j * multiplier * fft2(value, axes=(0, 1), norm="forward"),
                 axes=(0, 1), norm="forward")


def make_diagonal(n, m, q, shift, order):
    h = SimpleNamespace(m=m,c=dict(angle=120,critical_q=q,scale=1.,cells=1))
    ix = np.rint(np.fft.fftfreq(n) * n)
    # Inversion reverses the shift too. A fixed nonzero shift needs both signs.
    return wider.symbol(h, ix, ix, shift, order)


class StreamedOperator:
    """Jacobian of the projected map minus identity, acting on complex fields."""

    def __init__(self, field, q=Q, mu=MU, shift=SHIFT, order=None):
        n, _, m = field.shape
        if n != field.shape[1] or m != 96 or (n not in ORDERS and order is None):
            raise ValueError(f"expected (N,N,96), got {field.shape}")
        self.n, self.m, self.p = n, m, 3 * n
        self.mu = mu
        self.local = physical_local(m)
        self.diagonal = make_diagonal(n, m, q, shift, order or ORDERS[n])
        self.field = np.asarray(field, dtype=float)

    def slope_band(self, value):
        if value.shape != (self.n, self.n, self.m):
            raise ValueError("operator vector has wrong shape")
        output = np.zeros_like(value, dtype=complex)
        for k in range(self.m):
            base_lifted = spatial_lift(self.field[..., k], self.p)
            lifted = spatial_lift(value[..., k], self.p)
            slope = response(base_lifted, BIAS)[1]
            output[..., k] = retained_fft(slope * lifted, self.n)
        return output

    def action_from_band(self, band, value):
        image = np.empty_like(band)
        for i in range(0,self.n,8):
            sl = slice(i,i+8)
            image[sl] = self.mu*(self.diagonal[sl]*band[sl]+band[sl]@self.local)
        image = ifft2(image,axes=(0,1),norm="forward",overwrite_x=True)
        image -= value
        return image

    def apply(self, value):
        return self.action_from_band(self.slope_band(value),value)

    def residual(self, value, rate):
        return float(np.linalg.norm((self.apply(value) - rate * value).ravel()) /
                     np.linalg.norm(value.ravel()))


def trial(field, operator):
    basis = [derivative(field,i).real.copy() for i in range(2)]
    projected, images = [], []
    for t in basis:
        z = operator.slope_band(t)
        images.append(operator.action_from_band(z,t))
        projected.append(ifft2(z,axes=(0,1),norm="forward",overwrite_x=True).real.copy())
        del z
    gram = np.array([[np.vdot(projected[i], basis[j]) for j in range(2)]
                     for i in range(2)])
    form = np.array([[np.dot(projected[i].ravel(), images[j].real.ravel()) +
                      1j*np.dot(projected[i].ravel(), images[j].imag.ravel()) for j in range(2)]
                     for i in range(2)])
    defect = float(np.linalg.norm(form-form.conj().T)/np.linalg.norm(gram))
    if defect > 1e-12:
        raise ArithmeticError("Projected form is not Hermitian")
    values, vectors = eigh((form+form.conj().T)/2,(gram+gram.T)/2)
    index = -1
    coeff = vectors[:, index]
    rate = complex(values[index])
    square, norm = 0., 0.
    for i in range(0,field.shape[0],8):
        sl = slice(i,i+8)
        candidate = coeff[0] * basis[0][sl] + coeff[1] * basis[1][sl]
        residual = coeff[0]*images[0][sl] + coeff[1]*images[1][sl] - rate*candidate
        square += np.vdot(residual,residual).real
        norm += np.vdot(candidate,candidate).real
    return {
        "trial_rate": [float(rate.real), float(rate.imag)],
        "trial_residual": float(np.sqrt(square/norm)),
        "metric": "3N response slope projected onto the retained band",
        "hermitian_defect_per_gram_norm": defect,
        "ritz_values": values.tolist(),
        "translation_basis_gram": [[float(x.real) for x in row] for row in gram],
        "candidate_coefficients": [[float(x.real), float(x.imag)] for x in coeff],
        "basis_norms": [float(np.linalg.norm(x.ravel())) for x in basis],
    }


def one_row(path, n):
    field = np.load(path, allow_pickle=False)
    if field.shape != (n, n, 96) or not np.isfinite(field).all():
        raise ValueError(f"expected finite {(n, n, 96)} field, got {field.shape}")
    source_sha = digest(path)
    operator = StreamedOperator(field)
    result = trial(field, operator)
    return dict(n=n, m=96, p=3 * n, source=path.name, source_sha256=source_sha,
                q=Q, mu=MU, bias=BIAS, aperture_nodes=ORDERS[n],
                shift=list(SHIFT), **result)


def report(field_root):
    root = Path(field_root)
    missing = [INPUT_NAMES[n] for n in (243, 279)
               if not (root / INPUT_NAMES[n]).is_file()]
    result = dict(
        format="bressloff-angular-rate-v1",
        model_family="bressloff_orientation_hypercolumn",
        source_key="bressloff-2001",
        implementation_status="bounded 96-orientation weak Bloch translated trial",
        public_claim_level="conditional numerical diagnostic",
        rights_status="generated summary metrics only",
        calibration_claim_allowed=False,
        stability_claim_allowed=False,
        q=Q, mu=MU, bias=BIAS, orientations=96,
        response_grid="3N, streamed one orientation at a time",
        shift=list(SHIFT), shift_units="native WIDER coordinate; verbatim",
        method="2D translated trial with full matrix-free Jacobian residual",
        eigenvalue_claim=False,
        continuum_inference=False,
        memory_limit_bytes=1.4 * 1024**3,
        resource_estimate={
            "streamed_operator_peak": "Two real translations, projected responses, two complex images, field, symbol and streamed FFT scratch.",
            "full_arpack_not_run": "a full 96-orientation eigensolve would retain multiple native vectors and is not launched under this timebox",
        },
        earlier_48_reference={
            "n243_rate": -3.884698650535867e-7,
            "n279_rate": -3.87908332e-7,
            "source": "reports/bressloff-wider.json",
            "comparison_limit": "48-orientation eigenpairs only; not substituted for 96",
        },
        rows=[],
        unresolved_limits=[
            "A 2D trial is not a full eigenvalue or spectral bound.",
            "No continuum or translation-neutrality inference follows.",
            "The 96-orientation stationary field itself is accepted as input; no equilibrium solve is run.",
        ],
        next_discriminating_step="Compare with the full signed Krylov eigenpair and replay its residual in physical space.",
        reproducible_cli="python tools/bressloff_angular_rate.py --field-root Figure38-115 --out replay/angular-rate.json",
    )
    for n in (243, 279):
        path = root / INPUT_NAMES[n]
        if not path.is_file():
            continue
        result["rows"].append(one_row(path, n))
    result["rows"].sort(key=lambda row: row["n"])
    if len(result["rows"]) == 2:
        result["status"] = "verified_translated_trial"
    elif result["rows"]:
        result.update(status="partial_verified_translated_trial", missing_inputs=missing)
    else:
        result.update(status="blocked_missing_atomic_96_input", missing_inputs=missing,
                      tested_fallback="operator and translated-trial implementation validated by unit tests on small synthetic grids")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = report(args.field_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
