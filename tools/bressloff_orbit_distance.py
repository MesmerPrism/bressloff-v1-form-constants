"""Bracket the minimum RMS distance between two N45 fields on the full torus orbit."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from scipy.optimize import minimize

R = np.array([[1, -1], [1, 0]], dtype=int)
F = np.array([[1, -1], [0, -1]], dtype=int)


def symmetries(m):
    """Return all 12 spatial actions and their axial channel permutations."""
    if m % 3:
        raise ValueError("60-degree rotations require M divisible by three")
    for handed in (1, -1):
        for turn in range(6):
            spatial = np.linalg.matrix_power(R, turn)
            if handed < 0:
                spatial = spatial @ F
            axes = (handed * (np.arange(m) - turn * m // 3)) % m
            yield {"handed": handed, "turn": turn,
                   "matrix": spatial.tolist(), "axes": axes}


def rotated_coefficients(coeff, matrix, axes):
    """Rotate Fourier coefficients, dropping modes outside the retained square."""
    n, _, m = coeff.shape
    q = n // 2
    out = np.zeros_like(coeff)
    freqs = np.arange(-q, q + 1)
    for i in freqs:
        for j in freqs:
            k = np.array([i, j]) @ matrix.T
            if np.all(np.abs(k) <= q):
                out[k[0] + q, k[1] + q] = coeff[i + q, j + q, axes]
    return out


def _polynomial(c, theta):
    q = c.shape[0] // 2
    k = np.arange(-q, q + 1)
    phase = np.exp(1j * (k[:, None] * theta[0] + k[None, :] * theta[1]))
    return float(np.real(np.sum(c * phase)))


def correlation_bracket(u, v, grid=1024):
    """Return a lower/upper bracket for max translation correlation."""
    if u.shape != v.shape or u.ndim != 3:
        raise ValueError("fields must have equal (N,N,M) shapes")
    n = u.shape[0]
    U = fftshift(fft2(u, axes=(0, 1), norm="forward"), axes=(0, 1))
    V = fftshift(fft2(v, axes=(0, 1), norm="forward"), axes=(0, 1))
    # Parseval gives the spatial mean summed over channels; divide by M to
    # match the full-field RMS convention used for both norms.
    c = np.sum(np.conj(U) * V, axis=2) / u.shape[2]
    if grid < n or n % 2 == 0 or u.shape[1] != n:
        raise ValueError("expected an odd square band and a grid at least as wide")
    k = np.arange(-(n//2), n//2 + 1)
    padded = np.zeros((grid, grid), dtype=complex)
    padded[np.ix_(k % grid, k % grid)] = c
    samples = ifft2(padded, norm="forward").real
    flat = int(np.argmax(samples))
    ix, iy = np.unravel_index(flat, samples.shape)
    base = 2 * np.pi * np.array([ix, iy]) / grid
    half = np.pi / grid
    objective = lambda t: -_polynomial(c, t)
    result = minimize(objective, base, method="Nelder-Mead",
                      options={"xatol": 1e-13, "fatol": 1e-15, "maxiter": 200})
    cell = result.x if -result.fun > samples[ix, iy] else base
    lower = max(float(-result.fun), float(samples[ix, iy]))
    bound = float(np.sum(np.abs(c) * (np.abs(k[:, None]) + np.abs(k[None, :])) ** 2)
                  * 0.5 * (np.pi / grid) ** 2)
    upper = float(samples[ix, iy]) + bound
    if upper + 1.e-13*max(1., abs(lower)) < lower:
        raise ValueError("inconsistent correlation bracket")
    upper = max(lower, upper)
    return {"grid": grid, "grid_lower": float(samples[ix, iy]),
            "lower": lower, "upper": upper, "hessian_error": bound,
            "grid_index": [int(ix), int(iy)], "theta_rad": cell.tolist(),
            "optimizer_success": bool(result.success)}


def orbit_distance(reference, candidate, grid=1024):
    """Compute the minimum relative RMS distance over 12 symmetries/translations."""
    if reference.shape != candidate.shape:
        raise ValueError("reference and candidate shapes differ")
    ref_rms = float(np.sqrt(np.mean(reference * reference)))
    if ref_rms == 0:
        raise ValueError("zero reference RMS")
    ref_norm = float(np.mean(reference * reference))
    cand_norm = float(np.mean(candidate * candidate))
    coeff = fftshift(fft2(candidate, axes=(0, 1), norm="forward"), axes=(0, 1))
    rows = []
    for action in symmetries(reference.shape[2]):
        transformed = rotated_coefficients(coeff, np.array(action["matrix"]), action["axes"])
        transformed_field = ifft2(ifftshift(transformed, axes=(0, 1)), axes=(0, 1), norm="forward").real
        bracket = correlation_bracket(reference, transformed_field, grid)
        d2_low = max(0.0, ref_norm + cand_norm - 2 * bracket["upper"])
        d2_high = max(0.0, ref_norm + cand_norm - 2 * bracket["lower"])
        rows.append({"handed": action["handed"], "turn": action["turn"],
                     "matrix": action["matrix"], "relative_distance_lower": float(np.sqrt(d2_low) / ref_rms),
                     "relative_distance_upper": float(np.sqrt(d2_high) / ref_rms),
                     "correlation": bracket})
    best = min(rows, key=lambda x: x["relative_distance_upper"])
    return {"global_lower": min(r["relative_distance_lower"] for r in rows),
            "global_upper": best["relative_distance_upper"],
            "reference_rms": ref_rms, "candidate_rms": float(np.sqrt(cand_norm)),
            "symmetry_count": len(rows), "symmetries": rows, "best": best}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gain_metrics(field):
    import bressloff_connection as connection
    h = connection.b.Hexagon("even", field.shape[0], field.shape[2])
    x, y, z = h.waves.real @ field.ravel() / field.size
    return {"x": float(x), "y": float(y), "z": float(z), "rms": float(np.sqrt(np.mean(field * field)))}


def compare(name, switched, reverse, switched_path, reverse_path, gain, grid):
    result = orbit_distance(reverse, switched, grid)
    result.update({"name": name, "gain": gain, "reference": "reverse", "candidate": "switched",
                   "switched_sha256": sha256(switched_path), "reverse_sha256": sha256(reverse_path),
                   "switched_gain_metrics": gain_metrics(switched), "reverse_gain_metrics": gain_metrics(reverse),
                   "shapes": list(switched.shape)})
    return result


def main(args):
    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / "tools"))
    import bressloff_connection as connection
    switched10 = Path(args.switched10)
    switched_refined = Path(args.switched_refined)
    reverse10 = Path(args.connection_folder) / "reverse-45-0.npy"
    reverse_endpoint = Path(args.reverse_endpoint)
    checks = [{"path": label, "sha256": sha256(p), "shape": list(np.load(p, mmap_mode="r").shape)}
              for label, p in (("Figure38-115/switched-45-10.npy", switched10),
                              ("Figure38-115/switched-45-refined.npy", switched_refined),
                              ("Figure38-connection/reverse-45-0.npy", reverse10),
                              ("Figure38-116/matched_extension/reverse-45-endpoint.npy", reverse_endpoint))]
    # Exercise the documented loader for the exact 10% reverse state.
    loaded = connection.load_high(None, Path(args.connection_folder), 45, 0, "reverse")
    if not np.array_equal(loaded, np.load(reverse10, allow_pickle=False)):
        raise ValueError("load_high exact reverse state mismatch")
    report = {"format": "bressloff-orbit-distance-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "rights_status": "generated summary metrics only",
              "calibration_claim_allowed": False,
              "implementation_status": "global 12-symmetry all-translation Fourier distance bracket",
              "public_claim_level": "finite-grid diagnostic; no global branch claim",
              "retained_grid": 45, "orientations": 48,
              "method": {"fft": "fft2(norm='forward')", "normalization": "RMS of reverse reference",
                         "translation_grid": args.grid, "rotated_coefficient_policy": "zero extension outside retained square",
                         "full_norms": "unmodified Parseval field norms",
                         "symmetry_matrices": {"R": R.tolist(), "F": F.tolist()},
                         "channel_axes": "handed*(arange(M)-turn*M//3) mod M, turn=0..5",
                         "bracket": "local polynomial optimization; Taylor upper error with sum abs(cij)(|i|+|j|)^2 * 0.5*(pi/p)^2"},
              "input_verification": checks,
              "comparisons": [compare("exact_10_percent", np.load(switched10), loaded, switched10, reverse10, .1, args.grid),
                              compare("refined_10.4991428047_percent", np.load(switched_refined), np.load(reverse_endpoint),
                                      switched_refined, reverse_endpoint, .10499142804688863, args.grid)],
              "limits": ["The bracket is for the finite N45, M48 torus orbit only.",
                         "No continuum or global connection claim follows.",
                         "The 1024^2 grid and Taylor bound certify translation sampling up to the stated numeric error."],
              "next_discriminating_step": "Repeat the same-gain orbit bracket after independently continuing both states with smaller gain steps near any phase or distance turn.",
              "reproducible_cli": "python tools/bressloff_orbit_distance.py --root . --switched10 Figure38-115/switched-45-10.npy --switched-refined Figure38-115/switched-45-refined.npy --connection-folder Figure38-connection --reverse-endpoint Figure38-116/matched_extension/reverse-45-endpoint.npy --out replay/bressloff-orbit-distance.json"}
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--switched10", type=Path, required=True)
    parser.add_argument("--switched-refined", type=Path, required=True)
    parser.add_argument("--connection-folder", type=Path, required=True)
    parser.add_argument("--reverse-endpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid", type=int, default=1024)
    main(parser.parse_args())
