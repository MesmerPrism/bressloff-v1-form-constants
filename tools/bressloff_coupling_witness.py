"""Streamed lower/upper witness for the true response-variable coupling.

The input is the project-generated WIDER field archive.  One angular channel
is lifted, differentiated, inverted, Fourier transformed, and discarded at a
time.  No stationary solve or dense operator is formed.
"""

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from scipy.signal import resample

from bressloff_exchange import response
import bressloff_hexagon as hexagon
import bressloff_wider as wider


SHIFT = (0.009003755154396532, 0.004017676080134898)
CUTOFF = 99
ORIENTATIONS = 48
FIELDS = (243, 279)
FORMAT = "bressloff-coupling-witness-v1"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _load(root, name):
    return json.loads((root / "reports" / name).read_text(encoding="utf-8"))


def expected_fields(root):
    wider_report = _load(root, "bressloff-wider.json")
    control = _load(root, "bressloff-tail-control.json")
    trial = _load(root, "bressloff-tail-trial.json")
    wider_rows = {r["field"]["n"]: r["field"] for r in wider_report["rows"] if r["field"]["n"] in FIELDS}
    control_rows = {r["n"]: r for r in control["rows"] if r["n"] in FIELDS}
    trial_rows = {r["n"]: r for r in trial["rows"] if r["n"] in FIELDS}
    if set(wider_rows) != set(FIELDS) or set(control_rows) != set(FIELDS) or set(trial_rows) != set(FIELDS):
        raise ValueError("missing unique WIDER/control/trial field rows")
    for n in FIELDS:
        hashes = {wider_rows[n]["sha256"], control_rows[n]["sha256"], trial_rows[n]["sha256"]}
        if len(hashes) != 1:
            raise ValueError(f"cross-input field hash mismatch at N={n}")
        if wider_rows[n]["schedule"]["nodes"] != wider_rows[n]["schedule"]["nodes"]:
            raise ValueError("invalid aperture schedule")
    return wider_rows, control_rows, trial_rows


def _extract_fields(archive, expected, target):
    with zipfile.ZipFile(archive) as source:
        for n in FIELDS:
            name = f"corrected-{n}.npy"
            data = source.read(name)
            digest = sha256_bytes(data)
            if digest != expected[n]["sha256"]:
                raise ValueError(f"archive field hash mismatch at N={n}")
            path = target / name
            path.write_bytes(data)


def _high_mask(p):
    freq = np.rint(np.fft.fftfreq(p) * p).astype(int)
    return ((np.abs(freq)[:, None] > CUTOFF) |
            (np.abs(freq)[None, :] > CUTOFF))


def direct_modulation_check(inverse_slope, p, kx=CUTOFF, ky=CUTOFF):
    """Check FFT sign/wrap by direct multiplication of a unit plane wave."""
    plane = np.exp(2j * np.pi * (
        kx * np.arange(p)[:, None] + ky * np.arange(p)[None, :]) / p) / p
    direct = np.fft.fft2(inverse_slope * plane, norm="ortho")
    shifted = np.roll(np.roll(np.fft.fft2(inverse_slope, norm="ortho"), kx, axis=0), ky, axis=1) / p
    return float(np.max(np.abs(direct - shifted)))


def measure_field(path, n, expected, control_row):
    u = np.load(path, allow_pickle=False)
    if u.shape != (n, n, ORIENTATIONS):
        raise ValueError(f"unexpected field shape at N={n}: {u.shape}")
    p = 3 * n
    h = hexagon.Hexagon("even", n, ORIENTATIONS)
    v = np.cos(2 * np.pi * np.arange(ORIENTATIONS) / ORIENTATIONS)
    vnorm = float(v @ v)
    inverse_mean = np.zeros(ORIENTATIONS)
    lower_squared = []
    direct_error = 0.0
    minimum_slope = float("inf")
    maximum_slope = -float("inf")
    high = _high_mask(p)
    for channel in range(ORIENTATIONS):
        lifted = resample(resample(u[:, :, channel], p, axis=0), p, axis=1)
        slope = response(lifted, h.bias)[1]
        if not np.all(np.isfinite(slope)) or not np.all(slope > 0):
            raise ValueError(f"nonpositive/nonfinite sampled slope at N={n}, channel={channel}")
        minimum_slope = min(minimum_slope, float(slope.min()))
        maximum_slope = max(maximum_slope, float(slope.max()))
        inverse = 1.0 / slope
        inverse_mean[channel] = float(inverse.mean())
        coeff = np.fft.fft2(inverse, norm="ortho")
        shifted = np.roll(np.roll(coeff, CUTOFF, axis=0), CUTOFF, axis=1) / p
        lower_squared.append(float(np.sum(np.abs(shifted[high]) ** 2)))
        direct_error = max(direct_error, direct_modulation_check(inverse, p))
        del lifted, slope, inverse, coeff, shifted
    diagonal = wider.symbol(h, np.array([0.0]), np.array([0.0]), SHIFT,
                           expected["schedule"]["nodes"])[0, 0]
    local_rayleigh = float(v @ (h.local @ v) / vnorm)
    lateral_rayleigh = float(v @ (diagonal * v) / vnorm)
    if float(diagonal.min()) < -1e-14 or lateral_rayleigh < -1e-14:
        raise ValueError("signed WIDER k=0 lateral symbol is not nonnegative")
    mean_inverse_cosine = float((v * v) @ inverse_mean / vnorm)
    d_rayleigh = local_rayleigh + lateral_rayleigh
    schedule_error = float(expected["schedule"]["bound"])
    low_upper = mean_inverse_cosine - float(control_row["mu"]) * (d_rayleigh - schedule_error)
    coupling_lower = float(max(lower_squared) ** 0.5)
    finite_gap = float(control_row["high_gap"])
    uniform_gap = float(_load(Path(__file__).resolve().parents[1], "bressloff-tail-envelope.json")["uniform_guaranteed_gamma_H"])
    return {
        "n": n, "p": p, "field_sha256": expected["sha256"],
        "sampled_slope_definition": "response(bressloff Padded Fourier lift of archived field, bias=.01), one channel at a time",
        "slope_range": [minimum_slope, maximum_slope],
        "plane_wave": {"retained_index": [CUTOFF, CUTOFF], "unit_norm": True, "angular_channel": "single channel"},
        "frequency_convention": "np.fft.fftfreq signed indices; high iff abs(index)>99; positive plane wave shifts coefficients by +99,+99 with periodic wrap",
        "coupling_lower_bound": coupling_lower,
        "coupling_lower_bound_squared": coupling_lower * coupling_lower,
        "lower_bound_channel_squared": lower_squared,
        "direct_modulation_max_error": direct_error,
        "low_witness": {
            "spatial_periodic_index": [0, 0],
            "angular_vector": "cos(2*pi*j/48)",
            "mean_inverse_slope_weighted_rayleigh": mean_inverse_cosine,
            "local_rayleigh": local_rayleigh,
            "lateral_rayleigh": lateral_rayleigh,
            "lateral_symbol_min": float(diagonal.min()),
            "lateral_symbol_max": float(diagonal.max()),
            "aperture_nodes": expected["schedule"]["nodes"],
            "schedule_error_allowance": schedule_error,
            "low_margin_upper_bound": low_upper,
        },
        "finite_rule_high_gap": finite_gap,
        "uniform_tail_envelope_high_gap": uniform_gap,
        "finite_rule_penalty_lower_bound": coupling_lower * coupling_lower / finite_gap,
        "uniform_tail_penalty_lower_bound": coupling_lower * coupling_lower / uniform_gap,
        "finite_rule_lower_penalty_exceeds_low_upper": bool(coupling_lower * coupling_lower / finite_gap > low_upper),
        "uniform_lower_penalty_exceeds_low_upper": bool(coupling_lower * coupling_lower / uniform_gap > low_upper),
    }


def report(root, archive):
    expected, control, _trial = expected_fields(root)
    with tempfile.TemporaryDirectory(prefix="bressloff-coupling-witness-") as temp:
        target = Path(temp)
        _extract_fields(archive, expected, target)
        rows = [measure_field(target / f"corrected-{n}.npy", n, expected[n], control[n]) for n in FIELDS]
    return {
        "format": FORMAT,
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "public_claim_level": "conditional finite-field operator diagnostic",
        "implementation_status": "streamed 3N sampled-slope cross-block witness; no field solve",
        "references": ["bressloff-wider-v1", "bressloff-tail-control-v1", "bressloff-tail-trial-v1", "bressloff-tail-envelope-v3"],
        "orientation_count": ORIENTATIONS, "low_cutoff": CUTOFF, "shift": list(SHIFT),
        "cross_block": "P_H M^-1 P_L", "form": "C=M^-1-mu*D",
        "rows": rows,
        "hash_checks": "archive bytes cross-checked against wider, tail-control, and tail-trial field hashes",
        "interpretation": "The plane-wave result is a lower bound on the true global coupling norm, and the cosine result is an upper bound on the true low-block Rayleigh minimum. Their separation obstructs the scalar sufficient screen under both recorded high-gap assumptions. It is not a physical-instability claim.",
        "limitation": "Finite 3N sampled fields, fixed weak oblique shift, 48 angular channels, one retained-corner plane-wave witness, and the stated WIDER aperture schedule. No continuum or full operator norm is certified.",
        "next_discriminating_step": "Replace the global midpoint coupling by a certified nonuniform coupling estimate (or a full interval Schur complement) in the same response metric; improving only the low-block estimate cannot close this screen.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True, help="Figure38-wider-fields.zip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    args.out.write_text(json.dumps(report(args.root, args.states), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
