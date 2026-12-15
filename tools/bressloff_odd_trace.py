"""Bounded, independent continuation of the Figure 38 translation-free odd seed."""
import argparse
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2
from scipy.sparse.linalg import LinearOperator, gmres

import bressloff_connection as cn
import bressloff_roll_bridge as rb
import bressloff_sectors as sectors
import bressloff_triad as triad
from bressloff_beyond import Solver
from bressloff_oversample import Padded, b, independent_rhs


def scaled_amplitude(alpha, n):
    """Convert a normalized signed predictor to its N-dependent amplitude."""
    return float(alpha) * float(n) / 25.0


def admissible(p3n, p5n, independent, gauges, tolerance=1.5e-14):
    return max(float(p3n), float(p5n), float(independent), float(gauges)) <= tolerance


def invariant_product_phase(amplitudes):
    return float(np.angle(np.prod(np.asarray(amplitudes, dtype=complex))))


def invariant_phase_derivative(amplitudes, perturbation, h):
    """Derivative of arg(prod(a_j)) along a real physical perturbation."""
    amps = np.asarray(amplitudes, dtype=complex)
    if np.any(np.abs(amps) <= 1.e-14):
        raise ValueError("invariant phase is singular at a zero amplitude")
    da = h.waves.conj() @ np.asarray(perturbation).ravel() / perturbation.size
    return float(np.imag(np.sum(da / amps)))


def complex_amplitudes(h, u):
    return h.waves.conj() @ u.ravel() / u.size


def translations(u):
    n = u.shape[0]
    k = np.fft.fftfreq(n) * n
    uh = fft2(u, axes=(0, 1), norm="forward")
    dx = np.fft.ifft2(1j * k[:, None, None] * uh, axes=(0, 1), norm="forward").real.ravel()
    dy = np.fft.ifft2(1j * k[None, :, None] * uh, axes=(0, 1), norm="forward").real.ravel()
    q, _ = np.linalg.qr(np.column_stack((dx, dy)))
    return q[:, :2]


def odd_direction(h, u, e):
    a = Padded(h, 3 * h.n, e)
    block = triad.Odd(sectors.Field(a, u), (0.0, 0.0))
    rate, _err, vector = next(block.pair())
    del rate
    d = rb.physical_perturbation(vector)
    phase_slope = invariant_phase_derivative(complex_amplitudes(h, u), d, h)
    if abs(phase_slope) <= 1.e-14:
        raise ArithmeticError("odd vector has zero invariant-phase slope")
    d = (np.sign(phase_slope) * d).ravel()
    d -= translations(u) @ (translations(u).T @ d)
    return d / np.linalg.norm(d)


def seed(n):
    h = b.Hexagon("even", n, 48)
    zeros = {19: 0.011455436555961353, 25: 0.0114554365560951,
             31: 0.0114554365559380}
    path, _ = rb._anchor(h)
    for y in (0.004, 0.008, 0.01, 0.0128):
        path.append(cn.through(h, path[-2], path[-1], np.array([0.0, 1.0]), y))
    point = cn.through(h, path[-2], path[-1], np.array([0.0, 1.0]), zeros[n])
    return h, point


def _solve_at_alpha(h, base, direction, t, alpha, start, max_newton=18):
    u, e = start[0].copy(), float(start[1])
    history, gmres_codes = [], []
    target_gauge = float(alpha)
    for _ in range(max_newton):
        a = Padded(h, 3 * h.n, e)
        response, slope = b.response(a.lift(u), h.bias)
        f = a.rhs(u)
        col = h.c["critical_mu"] * a.native(response)
        gauges = np.r_[t.T @ (u - base.u).ravel(), direction @ (u - base.u).ravel() - target_gauge]
        merit = max(float(np.max(np.abs(f))), float(np.max(np.abs(gauges))))
        history.append(merit)
        if merit <= 8e-15:
            break

        def action(v):
            du = v[:-3].reshape(u.shape)
            de, lx, ly = v[-3:]
            top = (a.derivative(du, slope) + col * de).ravel()
            return np.r_[top + t[:, 0] * lx + t[:, 1] * ly,
                         t.T @ du.ravel(), direction @ du.ravel()]

        op = LinearOperator((u.size + 3, u.size + 3), matvec=action, dtype=float)
        pre_field = Solver(h).preconditioner(a.mu, slope)
        pre = LinearOperator((u.size + 3, u.size + 3),
                             matvec=lambda v: np.r_[-pre_field @ v[:-3], v[-3:]], dtype=float)
        rhs = np.r_[-f.ravel(), -gauges]
        gmres_history = []
        step, code = gmres(op, rhs, M=pre, rtol=2e-12, atol=2e-14,
                           restart=60, maxiter=8,
                           callback=gmres_history.append, callback_type="pr_norm")
        gmres_codes.append(int(code))
        linear_residual = np.linalg.norm(action(step) - rhs, ord=np.inf)
        if code or not np.isfinite(linear_residual) or linear_residual > 5.e-10:
            break
        old = merit
        accepted = False
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            tu = u + scale * step[:-3].reshape(u.shape)
            te = e + scale * step[-3]
            tf = Padded(h, 3 * h.n, te).rhs(tu)
            tg = np.r_[t.T @ (tu - base.u).ravel(), direction @ (tu - base.u).ravel() - target_gauge]
            if max(float(np.max(np.abs(tf))), float(np.max(np.abs(tg)))) < old:
                u, e, accepted = tu, te, True
                break
        if not accepted:
            break

    p3 = Padded(h, 3 * h.n, e)
    p5 = Padded(h, 5 * h.n, e)
    residual3 = float(np.max(np.abs(p3.rhs(u))))
    residual5 = float(np.max(np.abs(p5.rhs(u))))
    independent = float(np.max(np.abs(independent_rhs(p3, u))))
    gauges = np.r_[t.T @ (u - base.u).ravel(), direction @ (u - base.u).ravel() - target_gauge]
    amps = complex_amplitudes(h, u)
    amp_abs = np.abs(amps)
    odd_abs = float(np.linalg.norm(u - b.even(u)))
    translation_residual = float(np.max(np.abs(t.T @ (u - base.u).ravel())))
    return {
        "n": h.n, "alpha": float(alpha),
        "normalized_alpha": float(alpha) / (h.n / 25.0),
        "scaled_amplitude": float(alpha),
        "excess": float(e), "iterations": len(history), "residual_history": history,
        "residual_p3n": residual3, "residual_p5n": residual5,
        "independent_residual_p3n": independent, "gauge_residual_inf": float(np.max(np.abs(gauges))),
        "translation_residual": translation_residual,
        "amplitudes_complex": [[float(z.real), float(z.imag)] for z in amps],
        "amplitude_magnitudes": amp_abs.tolist(), "product_magnitude": float(abs(np.prod(amps)),),
        "invariant_product_phase": invariant_product_phase(amps),
        "inversion_odd_magnitude": odd_abs, "inversion_odd_relative": odd_abs / float(np.linalg.norm(u)),
        "gmres_codes": gmres_codes, "admissible_tight": admissible(residual3, residual5, independent,
                                                                     np.max(np.abs(gauges))),
        "status": "converged" if admissible(residual3, residual5, independent, np.max(np.abs(gauges)))
                  else "inconclusive_failure", "field": u, "gain": float(e),
    }


def trace_grid(n, alphas):
    h, base = seed(n)
    direction = odd_direction(h, base.u, base.e)
    t = translations(base.u)
    rows = []
    ordered = [*sorted((float(x) for x in alphas if x > 0.0)),
               *sorted((float(x) for x in alphas if x < 0.0), reverse=True)]
    for alpha in ordered:
        predictor = base.u + float(alpha) * direction.reshape(base.u.shape)
        row = _solve_at_alpha(h, base, direction, t, alpha, (predictor, base.e))
        rows.append(row)
    for row in rows:
        row.pop("field", None)
    return rows


def assemble(rows):
    matched = []
    for normalized in sorted({round(float(r["normalized_alpha"]), 12) for r in rows}):
        for sign in (-1, 1):
            peers = [r for r in rows if round(float(r["normalized_alpha"]), 12) == normalized
                     and (1 if r["alpha"] > 0 else -1) == sign and r["status"] == "converged"]
            if not peers:
                continue
            matched.append({
                "sign": sign, "normalized_alpha": normalized,
                "converged_grids": [int(r["n"]) for r in peers],
                "phase_range": float(max(r["invariant_product_phase"] for r in peers)
                                     - min(r["invariant_product_phase"] for r in peers)),
                "gain_range": float(max(r["gain"] for r in peers) - min(r["gain"] for r in peers)),
                "magnitude_max_range": float(max(np.max(r["amplitude_magnitudes"]) for r in peers)
                                              - min(np.max(r["amplitude_magnitudes"]) for r in peers)),
                "translation_residual_max": float(max(r["translation_residual"] for r in peers)),
                "residual_p3n_max": float(max(r["residual_p3n"] for r in peers)),
                "residual_p5n_max": float(max(r["residual_p5n"] for r in peers)),
                "independent_residual_p3n_max": float(max(r["independent_residual_p3n"] for r in peers)),
            })
    return {
        "format": "bressloff-odd-trace-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "implementation_status": "independent strict-residual odd continuation diagnostic",
        "public_claim_level": "bounded finite-grid numerical investigation; no global connection claim",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "kernel": "finite", "bias": 0.01, "orientations": 48,
        "seed_y": 0.011455436556,
        "normalized_alphas": [float(x) for x in np.linspace(-0.08, 0.08, 9) if x],
        "matched_comparisons": matched,
        "failed_cases": [{k: r[k] for k in ("n", "normalized_alpha", "status", "iterations", "gmres_codes")}
                         for r in rows if r["status"] != "converged"],
        "rows": rows,
        "criterion": "Figure 38 connection requires a continuous stationary path with matching invariant phase/gain and an admissible endpoint; this trace does not infer that from residual alone.",
        "limits": ["5N residual is an independent oversampled check, not a proof of continuum convergence.",
                   "Failed Newton steps are inconclusive rather than branch exclusion.",
                   "No equal-hexagon or positive-product endpoint was asserted without a converged row."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, nargs="+", default=[19, 25, 31])
    args = parser.parse_args()
    rows = []
    for n in args.n:
        alphas = np.linspace(-0.08, 0.08, 9) * float(n) / 25.0
        alphas = alphas[alphas != 0.0]
        rows.extend(trace_grid(n, alphas))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(assemble(rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
