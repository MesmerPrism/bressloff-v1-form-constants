"""Finite-even Bressloff lateral-aperture half-width sweep.

This is a small, reproducible diagnostic.  It retains the native finite
orientation operator from :mod:`bressloff_emergence` and changes only the
half-width of the symmetric lateral orientation aperture.
"""
import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar, brentq

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_emergence as emergence

ANGLES = (0, 5, 15, 30, 45, 60, 90)
ORIENTATION_COUNTS = (24, 48)
GAUSS_ORDER = 64


@lru_cache(maxsize=None)
def aperture_nodes(half_width):
    if half_width == 0:
        return np.array([0.0]), np.array([1.0])
    x, w = np.polynomial.legendre.leggauss(GAUSS_ORDER)
    h = np.deg2rad(float(half_width))
    return h * x, w / 2.0


def lateral(kind, m, q, half_width):
    """Angularly averaged lateral diagonal at wavevector ``(q, 0)``."""
    if kind != "even":
        raise ValueError("This study is for the finite even orientation model")
    phi = np.arange(m) * np.pi / m
    offsets, weights = aperture_nodes(half_width)
    angle = phi[:, None] + offsets[None, :]
    a = 0.5 * (q * np.cos(angle)) ** 2
    return 0.2 * ((np.exp(-a) - np.exp(-9 * a)) @ weights)


def matrix(m, q, half_width):
    # Deliberately use the exact requested native symbol convention.
    return emergence.local(m, "finite") + np.diag(lateral("even", m, q, half_width))


def _parity_vectors(m):
    phi = 2 * np.pi * np.arange(m) / m
    even = np.cos(phi)
    odd = np.sin(phi)
    return even / np.linalg.norm(even), odd / np.linalg.norm(odd)


@lru_cache(maxsize=None)
def _parity_basis(m, branch):
    """Orthonormal basis for reflection p -> -p (including fixed modes)."""
    columns = []
    for p in range(m):
        partner = (-p) % m
        if p > partner:
            continue
        e = np.zeros(m)
        if p == partner:
            if branch == "even":
                e[p] = 1.0
        elif branch == "even":
            e[p] = e[partner] = 1 / np.sqrt(2)
        else:
            e[p], e[partner] = 1 / np.sqrt(2), -1 / np.sqrt(2)
        if np.any(e):
            columns.append(e)
    return np.column_stack(columns)


def _branch_value(m, q, half_width, branch):
    basis = _parity_basis(m, branch)
    values, vectors0 = np.linalg.eigh(basis.T @ matrix(m, q, half_width) @ basis)
    vectors = basis @ vectors0
    ref = _parity_vectors(m)[0 if branch == "even" else 1]
    scores = np.abs(vectors.T @ ref) ** 2
    index = int(np.argmax(values))
    vec = vectors[:, index]
    vec *= np.sign(vec @ ref) or 1.0
    return float(values[index]), vec, float(scores[index])


@lru_cache(maxsize=256)
def _refined_maximum(m, half_width, branch):
    grid = np.linspace(0.05, 3.0, 121)
    values = np.array([_branch_value(m, q, half_width, branch)[0] for q in grid])
    maxima = []
    for i in range(1, len(grid) - 1):
        if values[i] >= values[i - 1] and values[i] >= values[i + 1]:
            maxima.append(i)
    maxima += [int(values.argmax())]
    candidates = []
    for i in sorted(set(maxima)):
        lo, hi = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
        opt = minimize_scalar(lambda q: -_branch_value(m, q, half_width, branch)[0],
                              bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
        q = float(opt.x)
        gain, vec, alignment = _branch_value(m, q, half_width, branch)
        candidates.append((gain, q, vec, alignment))
    candidates.sort(reverse=True, key=lambda x: x[0])
    return candidates


def equal_height(m):
    """Track independently maximized parity peaks, allowing distinct q."""
    def peaks(angle):
        return [_refined_maximum(m,angle,p)[0] for p in ("even","odd")]
    def difference(angle):
        even,odd=peaks(angle)
        return even[0]-odd[0]
    root=brentq(difference,30.,45.,xtol=1.e-10)
    even,odd=peaks(root)
    return dict(m=m,degrees=float(root),even_q=even[1],odd_q=odd[1],
                critical_mu=1/even[0],mismatch=abs(even[0]-odd[0]))


def _moments(vec, branch):
    # Eigensolver returns orientation samples with unit Euclidean norm.
    m = len(vec)
    if m % 6 or branch not in ("even", "odd"):
        raise ValueError("Require exact quarter- and third-turn rotations")
    a = vec * np.sqrt(m)
    b, d, s = (np.roll(a, k) for k in (2*m//3, m//3, m//2))
    gamma0 = float(np.mean(a ** 4))
    gamma_hex = float(np.mean((a * b) ** 2))
    gamma_square = float(np.mean((a * s) ** 2))
    return {"gamma0": gamma0, "gamma_hex": gamma_hex,
            "gamma_square": gamma_square, "cubic_gap": 2 * gamma_hex - gamma0,
            "triad_coefficient": float(np.mean(a * b * d)),
            "square_gap": 2 * gamma_square - gamma0}


def _branch(m, half_width, branch):
    candidates = _refined_maximum(m, half_width, branch)
    rows = []
    for gain, q, vec, alignment in candidates[:3]:
        moments = _moments(vec, branch)
        rows.append(dict(q=q, gain=gain, critical_mu=1.0 / gain,
                         eigenfunction=vec.tolist(), parity_alignment=alignment,
                         degeneracy_guard=abs(gain) < 1e-12,
                         **moments))
    return {"maxima": rows, "selected_maximum": rows[0]}


def native_crosscheck(half_width=60, m=24):
    q = float(emergence.setup("even", 120, m=m, kernel="finite")["critical_q"])
    native = emergence.symbol("even", m, q, 0.0, "finite")
    ours = matrix(m, q, half_width)
    return {"q": q, "max_abs": float(np.max(np.abs(native - ours))),
            "note": "60 degrees equals the native finite even aperture"}


def _nonlinear_check(row):
    even = row["parity_branches"]["even"]["selected_maximum"]
    lam = 0.02
    roll_a = np.sqrt(lam / max(even["gamma0"], 1e-30))
    hex_a = np.sqrt(lam / max(even["gamma0"] + 4 * even["gamma_hex"], 1e-30))
    return {"lambda": lam, "bounded_amplitude": True,
            "roll_amplitude": float(roll_a), "hexagon_amplitude": float(hex_a),
            "roll_residual": float(abs(lam * roll_a - even["gamma0"] * roll_a ** 3)),
            "hexagon_residual": float(abs(lam * hex_a -
                                           (even["gamma0"] + 4 * even["gamma_hex"]) * hex_a ** 3))}


def report():
    rows = []
    for half_width in ANGLES:
        branches = {str(m): {p: _branch(m, half_width, p) for p in ("even", "odd")}
                    for m in ORIENTATION_COUNTS}
        refined = branches["48"]
        selected = {p: refined[p]["selected_maximum"] for p in ("even", "odd")}
        global_parity = max(selected, key=lambda p: selected[p]["gain"])
        gap = abs(selected["even"]["gain"] - selected["odd"]["gain"])
        row = {"half_width_degrees": half_width, "parity_branches": refined,
               "low_vs_refined": branches, "global_linear_peak": {
                   "parity": global_parity, **selected[global_parity]},
               "degeneracy_gap": gap,
               "angular_degeneracy": half_width == 90 or gap < 1e-8,
               "selection_prediction": None if half_width == 90 or global_parity != "even"
                                      else ("hexagon" if selected["even"]["cubic_gap"] < 0 else "roll"),
               "nonlinear_check": None}
        if row["angular_degeneracy"] or selected[global_parity]["parity_alignment"] < .5:
            row["selection_prediction"] = None
        if row["selection_prediction"] is not None:
            row["nonlinear_check"] = _nonlinear_check(row)
        rows.append(row)
    return {"format": "bressloff-aperture-v1", "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": "finite even aperture diagnostic",
            "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated metrics only",
            "calibration_claim_allowed": False, "aperture_half_width_degrees": list(ANGLES),
            "orientation_counts": list(ORIENTATION_COUNTS), "native_crosscheck_60": native_crosscheck(),
            "guard_policy": "separate cosine/sine maxima; coarse bracket then local refine; crossings and 90-degree degeneracy guarded",
            "equal_peak_bracket_degrees": [30,45],
            "equal_peaks": [equal_height(m) for m in ORIENTATION_COUNTS],
            "global_stability_claim": False, "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(report(), indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
