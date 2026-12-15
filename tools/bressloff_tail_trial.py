"""Direct translation-trial check for the response-variable tail majorant."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.linalg import eigh

import bressloff_bandwidth as bw
import bressloff_joint as joint
import bressloff_wider as wider
from bressloff_tail_control import minimum_high_radius


SHIFT = (0.009003755154396532, 0.004017676080134898)
GRIDS = (243, 279)
DEFAULT_SHELL_CUTOFF = 4
RETAINED_CUTOFF = 99
FORMAT = "bressloff-tail-trial-v1"


def majorant_diagonal(diagonal, tau):
    """Pointwise lateral diagonal after replacing it by max(tau, diagonal)."""
    if tau < 0 or not np.isfinite(tau):
        raise ValueError("tau must be finite and nonnegative")
    return np.maximum(tau, diagonal)


def _fourier_diagonal(z, diagonal):
    coeff = fft2(z, axes=(0, 1), norm="forward")
    return ifft2(coeff * diagonal, axes=(0, 1), norm="forward").real


def _lateral(z, local, diagonal):
    return _fourier_diagonal(z, diagonal) + z @ local


def _matrix_from_bilinear(values):
    return np.array([[np.vdot(a, b).real for b in values] for a in values])


def generalized_diagnostic(gram, qform):
    """Minimum of qform[c]/gram[c] and its normalized two-vector witness."""
    gram = np.asarray(gram, dtype=float)
    qform = (np.asarray(qform, dtype=float) + np.asarray(qform, dtype=float).T) / 2
    values, vectors = eigh((qform + qform.T) / 2, (gram + gram.T) / 2)
    vector = vectors[:, 0]
    scale = np.sqrt(vector @ gram @ vector)
    vector = vector / scale
    residual = np.linalg.norm(qform @ vector - values[0] * (gram @ vector))
    return {"minimum": float(values[0]), "combination": vector.tolist(),
            "residual": float(residual)}


def _mats_for_diagonal(slope, basis, local, diagonal, mu):
    z = [slope * t for t in basis]
    gram = np.array([[np.vdot(basis[i], slope * basis[j]).real
                      for j in range(len(basis))] for i in range(len(basis))])
    dgram = np.array([[np.vdot(z[i], mu * _lateral(z[j], local, diagonal)).real
                       for j in range(len(z))] for i in range(len(z))])
    return gram, gram - dgram


def trial_matrices(slope, basis, local, diagonal, mu, tau, retained_cutoff,
                   shell_cutoff):
    """Return actual, all-mode majorant, and shell-truncated lower-bound forms."""
    n = slope.shape[0]
    if slope.shape != (n, n, slope.shape[2]) or any(t.shape != slope.shape for t in basis):
        raise ValueError("slope and translation basis shapes must agree")
    ix = np.rint(np.fft.fftfreq(n) * n).astype(int)
    retained = (np.abs(ix)[:, None] <= retained_cutoff) & (np.abs(ix)[None, :] <= retained_cutoff)
    actual_diag = diagonal * retained[:, :, None]
    major_diag = majorant_diagonal(diagonal, tau)
    shell = (np.abs(ix)[:, None] <= shell_cutoff) & (np.abs(ix)[None, :] <= shell_cutoff)
    lower_diag = tau + shell[:, :, None] * np.maximum(diagonal - tau, 0.0)
    gram, actual_q = _mats_for_diagonal(slope, basis, local, actual_diag, mu)
    _, major_q = _mats_for_diagonal(slope, basis, local, major_diag, mu)
    _, lower_q = _mats_for_diagonal(slope, basis, local, lower_diag, mu)
    return {"gram": gram, "actual_q": actual_q, "major_q": major_q,
            "lower_q": lower_q, "major_diagonal": major_diag,
            "lower_diagonal": lower_diag}


def dense_trial_check(slope, basis, local, diagonal, mu, tau, retained_cutoff):
    """Independent column-wise product check on a small grid."""
    n = slope.shape[0]
    ix = np.rint(np.fft.fftfreq(n) * n).astype(int)
    retained = ((np.abs(ix)[:, None] <= retained_cutoff) &
                (np.abs(ix)[None, :] <= retained_cutoff))[:, :, None]
    actual = diagonal * retained
    major = majorant_diagonal(diagonal, tau)

    def product(x, d):
        z = slope * x
        # C z = M^{-1}z - mu D z = x - mu D z; pair it with z_i.
        return x - mu * _lateral(z, local, d)

    out = {}
    for name, d in (("actual", actual), ("major", major)):
        out[name + "_q"] = np.array([[np.vdot(slope * basis[i], product(basis[j], d)).real
                                       for j in range(2)] for i in range(2)])
    return out


def _digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _load_state(states, n):
    name = f"corrected-{n}.npy"
    if states.is_dir():
        path = states / name
        data = path.read_bytes()
        return (np.load(io.BytesIO(data), allow_pickle=False), _digest_bytes(data),
                f"Figure38-wider-fields.zip:{name}")
    with ZipFile(states) as archive:
        data = archive.read(name)
    return np.load(io.BytesIO(data), allow_pickle=False), _digest_bytes(data), f"{states.name}:{name}"


def _derivative(u, axis):
    n = u.shape[axis]
    k = np.rint(np.fft.fftfreq(n) * n)
    shape = [1, 1, 1]
    shape[axis] = n
    return ifft2(1j * k.reshape(shape) * fft2(u, axes=(0, 1), norm="forward"),
                 axes=(0, 1), norm="forward").real


def _radius_and_tau(n, schedule_error):
    radius = minimum_high_radius(99, *SHIFT, bw.b.Hexagon("even", n, 48).c["critical_q"])
    tau = joint.tail_multiplier(radius["global_integer_radius"]) + schedule_error
    return radius, tau


def measure(states, n, shell_cutoff=DEFAULT_SHELL_CUTOFF, order_extra=128):
    data = json.loads((Path(__file__).resolve().parents[1] / "reports" /
                       "bressloff-wider.json").read_bytes())
    ref = next(row for row in data["rows"] if row["field"]["n"] == n)
    u, digest, source = _load_state(Path(states), n)
    if digest != ref["field"]["sha256"]:
        raise ValueError(f"WIDER field hash mismatch for N={n}")
    h = bw.b.Hexagon("even", n, 48)
    a = bw.op.Padded(h, 3 * n)
    slope = bw.b.response(a.lift(u), h.bias)[1]
    basis = [a.lift(_derivative(u, axis)) for axis in (0, 1)]
    radius, tau = _radius_and_tau(n, ref["field"]["schedule"]["bound"])
    p = 3 * n
    frequencies = np.rint(np.fft.fftfreq(p) * p).astype(int)
    order = ref["field"]["schedule"]["nodes"] + order_extra
    low_frequencies = frequencies[np.abs(frequencies) <= RETAINED_CUTOFF]
    diagonal_low = wider.symbol(h, low_frequencies, low_frequencies, SHIFT, order)
    # Outside the retained band the requested majorant uses tau, so no true
    # lateral symbol is needed there.  This keeps the full lifted trial under
    # the memory budget while preserving the exact low-mode comparison.
    diagonal = np.full((p, p, h.m), tau, dtype=float)
    diagonal[np.ix_(np.abs(frequencies) <= RETAINED_CUTOFF,
                    np.abs(frequencies) <= RETAINED_CUTOFF)] = diagonal_low
    # The native-vs-high-order check is only required on retained modes.
    native_low = wider.symbol(h, low_frequencies, low_frequencies, SHIFT,
                              ref["field"]["schedule"]["nodes"])
    mats = trial_matrices(slope, basis, h.local, diagonal, a.mu, tau, RETAINED_CUTOFF,
                          shell_cutoff)
    diagnostics = {}
    for name in ("actual_q", "major_q", "lower_q"):
        diagnostics[name[:-2]] = generalized_diagnostic(mats["gram"], mats[name])
    low = np.abs(frequencies) <= n // 2
    diagnostics["native_vs_high_order_low_max"] = float(
        np.max(np.abs(native_low - diagonal_low)))
    diagnostics["true_lateral_order"] = int(order)
    diagnostics["native_lateral_order"] = int(ref["field"]["schedule"]["nodes"])
    return {"n": n, "p": p, "m": 48, "source": source, "sha256": digest,
            "shift": list(SHIFT), "mu": a.mu, "slope_range": [float(slope.min()), float(slope.max())],
            "tail_radius": radius, "tau": float(tau), "retained_cutoff": RETAINED_CUTOFF,
            "shell_cutoff": shell_cutoff, "matrices": {k: v.tolist() for k, v in mats.items()
                                                         if k in ("gram", "actual_q", "major_q", "lower_q")},
            "diagnostics": diagnostics,
            "interpretation": "negative major trial rejects positivity of this sufficient C_major comparison only; it is not a physical stability claim"}


def report(states, shell_cutoff=DEFAULT_SHELL_CUTOFF, order_extra=128):
    rows = [measure(states, n, shell_cutoff, order_extra) for n in GRIDS]
    return {"format": FORMAT, "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "source_url": "https://doi.org/10.1098/rstb.2000.0769",
            "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
            "public_claim_level": "conditional numerical diagnostic",
            "implementation_status": "direct response-variable translation quadratic-form trial",
            "references": ["bressloff-wider-v1", "bressloff-joint-v1"],
            "kernel": "finite", "kind": "even", "bias": .01, "excess": .1,
            "cell_degrees": 120, "m": 48, "shift": list(SHIFT), "tail_multiplier_radius": 86.90663615450477,
            "continuum_limit": "not tested; finite 3N grid, fixed direction, finite orientation count",
            "translation_claim": "translation derivatives are trial vectors only; no stability claim",
            "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shell-cutoff", type=int, default=DEFAULT_SHELL_CUTOFF)
    parser.add_argument("--order-extra", type=int, default=128)
    args = parser.parse_args()
    result = report(args.states, args.shell_cutoff, args.order_extra)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
