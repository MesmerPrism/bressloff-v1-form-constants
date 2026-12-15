"""Positive Schur reduction and a corrected low-plane-wave obstruction.

For C=M^-1-mu*D, write V=M^-1-1/slope_max >= 0 and let H be the high block.
The Schur penalty is bounded by taking a supremum over high z:

  sup_z {2 Re <z,Vl>-<z,H z>}
  <= sup_z {2 Re <z,Vl>-delta||z||^2-<z,P_H V P_H z>}
  <= <l,V^2/(V+delta)l>.

The last relaxation removes the inserted P_H by allowing z in the entire
space.  The resulting reduced form is
T=cI-mu*D+V*delta/(V+delta) <= (c+delta)I-mu*D.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import bressloff_hexagon as hexagon
import bressloff_wider as wider
from bressloff_angular_rate import Q


FORMAT = "bressloff-schur-positive-v2"
SHIFT = (0.009003755154396532, 0.004017676080134898)
MU = 0.9953930048807454
SLOPE_MAX = 1/(1-.01**2)
SCHEDULES = {48: {243: 2273, 279: 2617}, 96: {243: 2273, 279: 2617}}


def schur_penalty(V, delta, low_dim):
    n = V.shape[0]
    low = np.arange(low_dim)
    high = np.arange(low_dim, n)
    Vhh = V[np.ix_(high, high)]
    Vhl = V[np.ix_(high, low)]
    H = delta * np.eye(len(high)) + Vhh
    return Vhl.T @ np.linalg.solve(H, Vhl)


def compressed_multiplication(V, delta, low_dim):
    vals, vecs = np.linalg.eigh(V)
    f = (vals * vals) / (vals + delta)
    F = (vecs * f) @ vecs.T
    return F[:low_dim, :low_dim]


def dense_checks(seed=116, trials=32):
    rng = np.random.default_rng(seed)
    max_eigenvalue_violation = 0.0
    max_entry_violation = 0.0
    for n in (3, 5, 8):
        for low_dim in (1, max(1, n // 2)):
            for _ in range(trials):
                q, _ = np.linalg.qr(rng.normal(size=(n, n)))
                vals = np.exp(rng.uniform(-4.0, 2.0, size=n))
                V = (q * vals) @ q.T
                delta = float(np.exp(rng.uniform(-3.0, 1.0)))
                lhs = schur_penalty(V, delta, low_dim)
                rhs = compressed_multiplication(V, delta, low_dim)
                eig_violation = float(np.max(np.linalg.eigvalsh(lhs - rhs)))
                max_eigenvalue_violation = max(max_eigenvalue_violation, eig_violation)
                max_entry_violation = max(max_entry_violation, float(np.max(lhs - rhs)))
    # In the commuting case the cross block vanishes, so the bound is
    # generally strict; this is a useful exact sanity check on the direction.
    V = np.diag([0.2, 0.7, 1.4, 2.0])
    commuting_lhs = schur_penalty(V, 0.13, 2)
    commuting_rhs = compressed_multiplication(V, 0.13, 2)
    commuting_lhs_norm = float(np.max(np.abs(commuting_lhs)))
    commuting_rhs_min = float(np.min(np.linalg.eigvalsh(commuting_rhs)))
    return {
        "seed": seed,
        "trials": trials * 3 * 2,
        "max_eigenvalue_violation": max_eigenvalue_violation,
        "max_entry_difference_not_a_test": max_entry_violation,
        "commuting_lhs_max_abs": commuting_lhs_norm,
        "commuting_rhs_min_eigenvalue": commuting_rhs_min,
        "passed": max_eigenvalue_violation <= 2e-12 and commuting_lhs_norm <= 2e-14 and commuting_rhs_min >= 0.0,
    }


def direct_wider_symbol(h, ix, iy, shift, order):
    """Independent small direct quadrature for the signed WIDER lateral term."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    angles = nodes * np.pi / 3.0
    phi = np.pi * (np.arange(h.m)[:, None] / h.m + nodes[None, :] / 3.0)
    co, si = np.cos(phi), np.sin(phi)
    x, y = wider.s.wave(h.c, np.asarray(ix)[:, None] + shift[0],
                        np.asarray(iy)[None, :] + shift[1])
    x, y = np.broadcast_arrays(x, y)
    out = np.empty((x.size, h.m))
    for point, (xx, yy) in enumerate(zip(x.ravel(), y.ravel())):
        z = 0.5 * (xx * co + yy * si) ** 2
        out[point] = 0.1 * ((np.exp(-z) - np.exp(-9.0 * z)) @ weights)
    return out.reshape(len(np.asarray(ix)), len(np.asarray(iy)), h.m)


def positive_midpoint_lower(h, ix, iy, shift, intervals=4096):
    """Rigorous positive-integrand lower sum using an analytic derivative bound."""
    t = (np.arange(intervals, dtype=float) + 0.5) * (2.0 / intervals) - 1.0
    phi = np.pi * (np.arange(h.m)[:, None] / h.m + t[None, :] / 3.0)
    co, si = np.cos(phi), np.sin(phi)
    x, y = wider.s.wave(h.c, np.asarray(ix)[:, None] + shift[0],
                        np.asarray(iy)[None, :] + shift[1])
    x, y = np.broadcast_arrays(x, y)
    out = np.empty((x.size, h.m))
    width = 2.0 / intervals
    for point, (xx, yy) in enumerate(zip(x.ravel(), y.ravel())):
        s = xx * co + yy * si
        z = 0.5 * s * s
        value = np.exp(-z) - np.exp(-9.0 * z)
        # |d/dz (exp(-z)-exp(-9z))| <= 10 and |z'| <= r^2*pi/3.
        lipschitz = 10.0 * (xx * xx + yy * yy) * np.pi / 3.0
        out[point] = 0.1 * np.maximum(0.0, value - lipschitz * width / 2.0).sum(axis=1) * width
    return out.reshape(len(np.asarray(ix)), len(np.asarray(iy)), h.m)


def plane_wave_witness(m, order):
    h = hexagon.Hexagon("even", 11, m)
    # Keep the WIDER wave number fixed instead of reoptimizing at M=96.
    h.c["critical_q"] = Q
    angular = np.cos(2.0 * np.pi * np.arange(m) / m)
    angular /= np.linalg.norm(angular)
    local = float(angular @ h.local @ angular)
    diagonal = wider.symbol(h, np.array([1.0]), np.array([0.0]), SHIFT, order)[0, 0]
    lateral = float(angular @ (diagonal * angular))
    direct = direct_wider_symbol(h, [1.0], [0.0], SHIFT, 96)[0, 0]
    direct_lateral = float(angular @ (direct * angular))
    positive_lower = positive_midpoint_lower(h, [1.0], [0.0], SHIFT)[0, 0]
    positive_lateral_lower = float(angular @ (positive_lower * angular))
    return {
        "spatial_index": [1, 0],
        "q": Q,
        "angular_vector": "cos(2*pi*j/m), unit normalized",
        "local_rayleigh": local,
        "lateral_rayleigh": lateral,
        "D_rayleigh": local + lateral,
        "direct_small_order_96_lateral": direct_lateral,
        "direct_vs_validated_abs_error": abs(lateral - direct_lateral),
        "positive_midpoint_lateral_lower_bound": positive_lateral_lower,
        "positive_midpoint_intervals": 4096,
        "lateral_symbol_min": float(diagonal.min()),
        "lateral_symbol_max": float(diagonal.max()),
        "signed_formula": ".1 * raw Legendre weights * (exp(-z)-exp(-9*z)), z=.5*(x*cos(phi)+y*sin(phi))^2",
    }


def report_level_bound(root):
    control = json.loads((root / "reports" / "bressloff-tail-control.json").read_text())
    envelope = json.loads((root / "reports" / "bressloff-tail-envelope.json").read_text())
    angular_envelope = json.loads((root / "reports" / "bressloff-angular-envelope.json").read_text())
    slope_max = SLOPE_MAX
    delta_uniform = float(envelope["uniform_guaranteed_gamma_H"]) - 1e-12
    rows = []
    for row in control["rows"]:
        n = int(row["n"])
        slope_min = float(row["slope_min"])
        c = 1.0 / slope_max
        field_rows = []
        for m in (48, 96):
            witness = plane_wave_witness(m, SCHEDULES[m][n])
            rounding_allowance = 1.0e-14
            d_lower = witness["local_rayleigh"] + witness["positive_midpoint_lateral_lower_bound"] - rounding_allowance
            delta_m = delta_uniform if m == 48 else float(angular_envelope["uniform_guaranteed_gamma_H"]) - 1e-12
            upper = c + delta_m - MU * d_lower
            delta_critical = MU * d_lower - c
            field_rows.append({
                "orientation_count": m,
                "witness": witness,
                "quadrature_lower_allowance": rounding_allowance,
                "D_lower_bound": d_lower,
                "reduced_form_rayleigh_upper_bound": upper,
                "minimum_delta_to_avoid_this_obstruction": delta_critical,
                "actual_uniform_delta": delta_m,
                "margin_source": "bressloff-tail-envelope-v3" if m == 48 else "bressloff-angular-envelope-v1",
                "strictly_negative_upper_bound": upper < 0.0,
            })
        rows.append({
            "n": n,
            "slope_min": slope_min,
            "slope_max": slope_max,
            "delta_uniform": delta_uniform,
            "c": c,
            "orientation_rows": field_rows,
        })
    return rows


def build_report(root):
    dense = dense_checks()
    rows = report_level_bound(root)
    return {
        "format": FORMAT,
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "public_claim_level": "conditional finite-field operator diagnostic",
        "implementation_status": "verified positive Schur reduction and corrected M48/M96 low-plane-wave obstruction",
        "premises": [
            "V=M^-1-1/slope_max is self-adjoint and positive",
            "H >= delta I + P_H V P_H with delta>0",
            "cross block is P_H V P_L because the identity and D preserve the Fourier split",
        ],
        "derivation": "For l in the low space, the Schur penalty is sup_z [2 Re<z,Vl>-<z,Hz>] over high z. Replace H by its lower bound delta I+P_HVP_H, then relax z from the high space to the entire space. Completing that square gives <l,V(delta I+V)^-1 V l>=<l,V^2/(V+delta)l>. Hence the reduced low form is T=cI-mu D+V delta/(V+delta) <= (c+delta)I-mu D.",
        "dense_exact_checks": dense,
        "rows": rows,
        "conclusion": "For both M48 and M96, the exact k=(1,0) cosine witness has a strictly negative upper bound for the reduced form, using positive midpoint lower integration with an analytic Lipschitz error. Therefore this positive-coercivity screen cannot certify C positivity under the stated premises. It does not prove a physical unstable eigenvalue.",
        "unresolved_limits": ["finite WIDER fields and sampled slope bounds", "midpoint lower bound is for the stated finite witness and does not certify the full spectrum", "no continuum or full-spectrum claim"],
        "next_discriminating_step": "Use a frequency-dependent Schur estimate or a different coercivity decomposition; the present reduced-form positivity test is ruled out by the low plane wave.",
        "reproducible_cli": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/bressloff_schur_positive.py --out reports/bressloff-schur-positive.json",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(build_report(args.root), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
