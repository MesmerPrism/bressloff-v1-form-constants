"""Low-memory geometry study of the N33/M96 WIDER cutoff crossing.

This is deliberately a geometry diagnostic.  It replays the production
``searchsorted`` window, but never constructs a full geometry or symbol.
"""
import argparse
import json
import math
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

Q_DEFAULT = 1.0036017573926368
M_DEFAULT = 96
CUTOFF = 10.0
PADDING = 1.0e-12
DISK = 3.7e-5
MIN_ENUMERATED_CLEARANCE = 0.03601757392636884


def schedule(q, n, tolerance=1.0e-8):
    r = math.sqrt(0.75) * q * n
    candidate = 3.0 * np.arange(10, 401) / (100.0 * math.pi * r)
    imag = r * np.sinh(math.pi * np.sinh(candidate) / 3.0)
    log_constant = math.log(1.6) + 4.5 * imag**2 - np.log(-np.expm1(-candidate))
    orders = np.ceil((log_constant - math.log(tolerance)) / (2.0 * candidate)).astype(int)
    k = int(np.argmin(orders))
    return int(orders[k])


def lattice_indices(n):
    return np.rint(np.fft.fftfreq(n) * n).astype(int)


def angular_padding_clearance(ns=(21, 27, 33), q=Q_DEFAULT, disk=DISK):
    """Enumerate the three disk lattices and certify one periodic copy."""
    best = None
    for n in ns:
        indices = lattice_indices(n)
        ii, jj = np.meshgrid(indices, indices, indexing="ij")
        radius = q * np.sqrt(ii * ii - ii * jj + jj * jj)
        z = np.unravel_index(int(np.argmin(np.abs(radius - CUTOFF))), radius.shape)
        candidate = {
            "n": int(n), "i": int(ii[z]), "j": int(jj[z]),
            "radius": float(radius[z]), "clearance": float(abs(radius[z] - CUTOFF)),
        }
        if best is None or candidate["clearance"] < best["clearance"]:
            best = candidate
    shift_radius_loss = q * math.sqrt(1.5) * disk
    lower_clearance = best["clearance"] - shift_radius_loss
    angular_width_upper = 2.0 * (math.asin(CUTOFF / (CUTOFF + lower_clearance)) + PADDING)
    return {
        "enumerated_grids": [int(n) for n in ns],
        "minimum_abs_radius_minus_cutoff": best["clearance"],
        "minimum_witness": best,
        "shift_radius_loss_upper": shift_radius_loss,
        "clearance_after_shift_disk": lower_clearance,
        "angular_width_upper": angular_width_upper,
        "less_than_pi": bool(angular_width_upper < math.pi),
        "single_periodic_copy_guaranteed": bool(angular_width_upper < math.pi),
        "argument": "width <= 2*(asin(10/(10+clearance_after_shift_disk))+1e-12) < pi; hence no duplicated periodic copy",
    }


def geometry(q, ii, jj, shift):
    """Return lattice-wave coordinates without making an N-by-N geometry."""
    sx, sy = shift
    return q * (ii + (jj + sy) * -0.5 + sx), q * ((jj + sy) * math.sqrt(0.75))


def production_window(x, y, m, nodes, shift_padding=True):
    """Replay WIDER.symbol's retained periodic-node intervals."""
    t, _ = np.polynomial.legendre.leggauss(nodes)
    angles = t * math.pi / 3.0
    phi = math.pi * (np.arange(m)[:, None] / m + t[None, :] / 3.0)
    periodic = np.concatenate((angles - math.pi, angles, angles + math.pi))
    radius = np.hypot(x, y)
    half = np.arcsin(CUTOFF / np.maximum(radius, CUTOFF))[:, None]
    delta = np.arctan2(y, x)[:, None] - math.pi * np.arange(m)[None, :] / m
    center = delta % math.pi - math.pi / 2.0
    pad = PADDING if shift_padding else 0.0
    left = np.searchsorted(periodic, center - half - pad)
    right = np.searchsorted(periodic, center + half + pad)
    all_nodes = radius <= CUTOFF
    left[all_nodes, :] = nodes
    right[all_nodes, :] = 2 * nodes
    return left, right, t, phi


def scan_closest(n, q, m=M_DEFAULT, chunk=64):
    nodes = schedule(q, n)
    t, _ = np.polynomial.legendre.leggauss(nodes)
    phi = math.pi * (np.arange(m)[:, None] / m + t[None, :] / 3.0)
    co, si = np.cos(phi), np.sin(phi)
    ix = lattice_indices(n)
    best = None
    total = n * n
    for start in range(0, total, chunk):
        flat = np.arange(start, min(start + chunk, total))
        ii, jj = ix[flat // n], ix[flat % n]
        x, y = geometry(q, ii.astype(float), jj.astype(float), (0.0, 0.0))
        projection = x[:, None, None] * co[None, :, :] + y[:, None, None] * si[None, :, :]
        dux = q * co
        duy = q * (-0.5 * co + math.sqrt(0.75) * si)
        du_norm = np.hypot(dux, duy)
        distance = np.abs(np.abs(projection) - CUTOFF) / du_norm[None, :, :]
        z = np.unravel_index(int(np.argmin(distance)), distance.shape)
        candidate = {
            "distance": float(distance[z]), "i": int(ii[z[0]]), "j": int(jj[z[0]]),
            "channel": int(z[1]), "node": int(z[2]),
            "projection": float(projection[z]),
            "radius": float(math.hypot(x[z[0]], y[z[0]])),
            "angle": float(phi[z[1], z[2]]),
            "du": [float(dux[z[1], z[2]]), float(duy[z[1], z[2]])],
            "du_norm": float(du_norm[z[1], z[2]]),
        }
        if best is None or candidate["distance"] < best["distance"]:
            best = candidate
    best["nodes"] = nodes
    best["unpad_distance_formula"] = "abs(abs(projection)-10)/norm(du); du is the lattice-shift projection derivative"
    return best


def membership_summary(n, q, shift, witness, m=M_DEFAULT, chunk=64, compare_to=None):
    nodes = schedule(q, n)
    ix = lattice_indices(n)
    retained = 0
    full_points = 0
    mismatch = 0
    witness_hit = None
    total = n * n
    for start in range(0, total, chunk):
        flat = np.arange(start, min(start + chunk, total))
        ii, jj = ix[flat // n], ix[flat % n]
        x, y = geometry(q, ii.astype(float), jj.astype(float), shift)
        left, right, _, _ = production_window(x, y, m, nodes)
        counts = right - left
        retained += int(counts.sum())
        full_points += int(np.count_nonzero(np.hypot(x, y) <= CUTOFF))
        if compare_to is not None:
            x2, y2 = geometry(q, (-ii).astype(float), (-jj).astype(float),
                              (-shift[0], -shift[1]))
            l2, r2, _, _ = production_window(x2, y2, m, nodes)
            mismatch += int(np.count_nonzero((left != l2) | (right != r2)))
        if witness_hit is None:
            matches = np.flatnonzero((ii == witness["i"]) & (jj == witness["j"]))
            if len(matches):
                k = int(matches[0])
                l, r = int(left[k, witness["channel"]]), int(right[k, witness["channel"]])
                witness_hit = bool(np.any((np.arange(l, r) % nodes) == witness["node"]))
    return {"shift": [float(shift[0]), float(shift[1])], "retained_node_memberships": retained,
            "full_copy_points": full_points, "witness_retained": witness_hit,
            "inversion_interval_mismatch": mismatch}


def study(n=33, q=Q_DEFAULT, m=M_DEFAULT):
    witness = scan_closest(n, q, m)
    direction = np.array(witness["du"], dtype=float) / witness["du_norm"]
    direction *= 1.0 if abs(witness["projection"]) < CUTOFF else -1.0
    direction *= 1.0 if witness["projection"] >= 0 else -1.0
    crossing = direction * witness["distance"]
    eps = 0.1 * witness["distance"]
    low = crossing * (1.0 - 0.1)
    high = crossing * (1.0 + 0.1)
    before = membership_summary(n, q, low, witness, m)
    after = membership_summary(n, q, high, witness, m)
    inv = membership_summary(n, q, high, witness, m, compare_to=True)
    radius = witness["radius"]
    angular_padding_shift = math.sqrt(max(radius * radius - CUTOFF * CUTOFF, 0.0)) * PADDING / witness["du_norm"]
    tail = 0.2 * math.exp(-50.0)
    return {
        "format": "bressloff-translation-cutoff-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": f"finite N{n}/M{m} retained-window geometry diagnostic",
        "public_claim_level": "conditional finite-grid diagnostic; no minimality claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "eigenvalue_claim": False,
        "continuum_inference": False,
        "n": n, "m": m, "q": q, "cutoff": CUTOFF, "shift_disk_radius": DISK,
        "schedule_nodes": witness["nodes"], "chunk_points": 64,
        "witness": witness,
        "bracket": {"direction": direction.tolist(), "crossing_shift": crossing.tolist(),
                    "half_width_fraction": 0.1, "before": before, "after": after,
                    "membership_changed": before["witness_retained"] != after["witness_retained"],
                    "global_retained_count_changed": before["retained_node_memberships"] != after["retained_node_memberships"]},
        "inversion_pair": {"tested_at": high.tolist(), "exact_interval_mismatch_count": inv["inversion_interval_mismatch"],
                           "retained_count": inv["retained_node_memberships"],
                           "pair_check_passed": inv["inversion_interval_mismatch"] == 0},
        "angular_padding": {"rule": "searchsorted bounds padded by +/-1e-12 radians",
                             "estimated_shift_scale": angular_padding_shift,
                             "separate_from_unpadded_distance": True},
        "tail_scale": {"omitted_per_channel_conservative_bound": tail,
                        "retained_symbol_absolute_bound": 0.2,
                        "kernel_at_cutoff": math.exp(-50.0),
                        "note": "The omitted bound is the full 2-unit quadrature mass times 0.1 exp(-50); it is not a spectral error bound."},
        "scope": [f"N{n}/M{m} production membership only", "same-direction local bracket", "un-padded distance is floating-point geometry, not rigorous minimality"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=33)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [study(args.n)]
    if args.n == 33:
        rows += [study(n) for n in (21, 27)]
    report = {
        "format": "bressloff-translation-cutoff-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "finite N21/N27/N33 M96 retained-window geometry diagnostic",
        "public_claim_level": "conditional finite-grid diagnostic; no minimality claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "eigenvalue_claim": False,
        "continuum_inference": False,
        "reproducible_cli": "python tools/bressloff_translation_cutoff.py --out reports/bressloff-translation-cutoff.json",
        "status": "verified_geometry_only",
        "angular_padding_clearance": angular_padding_clearance(),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
