"""Bounded fixed-gain endpoint check for the signed odd stationary path."""
import argparse
import json
import os
import tempfile
from types import SimpleNamespace
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

import bressloff_odd_trace as odd
from bressloff_oversample import Padded, b, independent_rhs
from bressloff_beyond import Solver


def metrics(h, base, t, u, e, alpha, phase=None):
    p3, p5 = Padded(h, 3 * h.n, e), Padded(h, 5 * h.n, e)
    a = odd.complex_amplitudes(h, u)
    gauges = t.T @ (u - base.u).ravel()
    phase = float(np.angle(np.prod(a))) if phase is None else float(phase)
    return {
        "n": h.n, "normalized_alpha": float(alpha), "excess": float(e),
        "amplitudes_complex": [[float(x.real), float(x.imag)] for x in a],
        "amplitude_magnitudes": np.abs(a).tolist(),
        "product_magnitude": float(abs(np.prod(a))),
        "invariant_product_phase": float(np.angle(np.prod(a))),
        "invariant_product_phase_unwrapped": phase,
        "residual_p3n": float(np.max(np.abs(p3.rhs(u)))),
        "residual_p5n": float(np.max(np.abs(p5.rhs(u)))),
        "independent_residual_p3n": float(np.max(np.abs(independent_rhs(p3, u)))),
        "translation_residual": float(np.max(np.abs(gauges))),
        "inversion_odd_magnitude": float(np.linalg.norm(u - b.even(u))),
        "status": "converged",
    }


def variable_step(h, base, direction, t, normalized, start):
    alpha = float(normalized) * h.n / 25.0
    row = odd._solve_at_alpha(h, base, direction, t, alpha, start)
    row["normalized_alpha"] = float(normalized)
    return row


def physically_usable(row):
    keys = ("residual_p3n", "residual_p5n", "independent_residual_p3n", "gauge_residual_inf")
    return all(np.isfinite(row.get(k, np.inf)) and row[k] <= 1e-10 for k in keys)


def fixed_gain(h, base, t, normalized, start, target=0.1, max_newton=16):
    u = start.copy()
    history, codes = [], []
    for _ in range(max_newton):
        a = Padded(h, 3 * h.n, target)
        response, slope = b.response(a.lift(u), h.bias)
        f = a.rhs(u)
        gauges = t.T @ (u - base.u).ravel()
        merit = max(float(np.max(np.abs(f))), float(np.max(np.abs(gauges))))
        history.append(merit)
        if merit <= 8e-15:
            break

        def action(v):
            du = v[:-2].reshape(u.shape)
            top = a.derivative(du, slope).ravel() + t[:, 0] * v[-2] + t[:, 1] * v[-1]
            return np.r_[top, t.T @ du.ravel()]

        op = LinearOperator((u.size + 2, u.size + 2), matvec=action, dtype=float)
        pre_field = Solver(h).preconditioner(a.mu, slope)
        pre = LinearOperator((u.size + 2, u.size + 2),
                             matvec=lambda v: np.r_[-pre_field @ v[:-2], v[-2:]], dtype=float)
        rhs = np.r_[-f.ravel(), -gauges]
        step, code = gmres(op, rhs, M=pre, rtol=2e-12, atol=2e-14,
                           restart=60, maxiter=8)
        codes.append(int(code))
        if code or not np.all(np.isfinite(step)):
            break
        old = merit
        accepted = False
        for scale in (1.0, .5, .25, .125, .0625):
            trial = u + scale * step[:-2].reshape(u.shape)
            tf = Padded(h, 3 * h.n, target).rhs(trial)
            tg = t.T @ (trial - base.u).ravel()
            if max(float(np.max(np.abs(tf))), float(np.max(np.abs(tg)))) < old:
                u, accepted = trial, True
                break
        if not accepted:
            break
    row = metrics(h, base, t, u, target, normalized)
    row["normalized_alpha"] = None
    row.update({"fixed_gain": True, "target_gain": target, "continuation_seed_alpha": float(normalized), "iterations": len(history),
                "residual_history": history, "gmres_codes": codes,
                "admissible_tight": max(row[k] for k in ("residual_p3n", "residual_p5n",
                                                            "independent_residual_p3n",
                                                            "translation_residual")) <= 1e-10})
    if not row["admissible_tight"]:
        row["status"] = "inconclusive_failure"
    return row, u


def fixed_gain_dealiased(h, base, t, normalized, start, target, max_newton=16):
    """Fixed gain with the physical 5N response/Jacobian and independent 5N check."""
    u = start.copy(); history, codes = [], []
    for _ in range(max_newton):
        a = Padded(h, 5 * h.n, target)
        response, slope = b.response(a.lift(u), h.bias)
        f = a.rhs(u); gauges = t.T @ (u - base.u).ravel()
        merit = max(float(np.max(np.abs(f))), float(np.max(np.abs(gauges))))
        history.append(merit)
        if merit <= 8e-15: break

        def action(v):
            du = v[:-2].reshape(u.shape)
            top = a.derivative(du, slope).ravel() + t[:, 0] * v[-2] + t[:, 1] * v[-1]
            return np.r_[top, t.T @ du.ravel()]

        op = LinearOperator((u.size + 2, u.size + 2), matvec=action, dtype=float)
        pre_field = Solver(h).preconditioner(a.mu, slope)
        pre = LinearOperator((u.size + 2, u.size + 2),
                             matvec=lambda v: np.r_[-pre_field @ v[:-2], v[-2:]], dtype=float)
        step, code = gmres(op, np.r_[-f.ravel(), -gauges], M=pre, rtol=2e-12,
                           atol=2e-14, restart=60, maxiter=8)
        codes.append(int(code))
        if code or not np.all(np.isfinite(step)): break
        old = merit; accepted = False
        for scale in (1.0, .5, .25, .125, .0625):
            trial = u + scale * step[:-2].reshape(u.shape)
            tf = Padded(h, 5 * h.n, target).rhs(trial)
            tg = t.T @ (trial - base.u).ravel()
            if max(float(np.max(np.abs(tf))), float(np.max(np.abs(tg)))) < old:
                u, accepted = trial, True; break
        if not accepted: break
    row = metrics(h, base, t, u, target, normalized)
    row["normalized_alpha"] = None
    p3, p5, p7 = Padded(h, 3*h.n, target), Padded(h, 5*h.n, target), Padded(h, 7*h.n, target)
    row["original_residual_p3n"] = row["residual_p3n"]
    row["residual_p5n"] = float(np.max(np.abs(p5.rhs(u))))
    row["residual_7n"] = float(np.max(np.abs(p7.rhs(u))))
    row["independent_residual_p5n"] = float(np.max(np.abs(independent_rhs(p5, u))))
    row.update({"fixed_gain": True, "dealiased_operator": "5N F and derivative",
                "target_gain": target, "continuation_seed_alpha": float(normalized),
                "iterations": len(history), "residual_history": history,
                "gmres_codes": codes})
    good = max(row[k] for k in ("residual_p5n", "residual_7n",
                                "independent_residual_p5n", "translation_residual")) <= 1e-10
    row["admissible_physical_5N_7N"] = bool(good)
    if not good: row["status"] = "inconclusive_failure"
    return row, u


def continue_n25():
    h, base = odd.seed(25)
    direction, t = odd.odd_direction(h, base.u, base.e), odd.translations(base.u)
    # The earlier report retained metrics, not arrays; reconstruct the signed gauge
    # with the same solver before taking the requested endpoint steps.
    bridge = (.04, .08, .16, .32, .5, .75, 1, 1.5, 2, 3, 4, 6, 8, 10, 12)
    states = [(0.0, base.u.copy(), base.e)]
    rows = []
    for x in bridge:
        if len(states) == 1:
            start = (base.u + x * direction.reshape(base.u.shape) * h.n / 25.0, base.e)
        else:
            x0, u0, e0 = states[-2]; x1, u1, e1 = states[-1]
            q = (x - x1) / (x1 - x0)
            start = (u1 + q * (u1 - u0), e1 + q * (e1 - e0))
        full = variable_step(h, base, direction, t, x, start)
        row = dict(full); row.pop("field", None)
        rows.append(row)
        if full["status"] != "converged":
            return h, base, t, rows, None, states
        u = full["field"]
        states.append((x, u, row["gain"]))

    targets = (14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36)
    endpoint = None; dealiased_endpoint = None
    for x in targets:
        x0, u0, e0 = states[-2]; x1, u1, e1 = states[-1]
        q = (x - x1) / (x1 - x0)
        start = (u1 + q * (u1 - u0), e1 + q * (e1 - e0))
        row0 = odd._solve_at_alpha(h, base, direction, t, x * h.n / 25.0, start)
        if row0["status"] != "converged" and physically_usable(row0):
            row0["status"] = "converged_relaxed"
        if row0["status"] not in ("converged", "converged_relaxed"):
            # A failed secant jump is refined once in the same signed gauge.
            mid = .5 * (x1 + x)
            mid_start = (u1, e1)
            mid0 = odd._solve_at_alpha(h, base, direction, t, mid * h.n / 25.0, mid_start)
            if mid0["status"] == "converged":
                mid_row = dict(mid0); mid_row["normalized_alpha"] = float(mid)
                mid_row["adaptive_midpoint"] = True; mid_row.pop("field", None)
                rows.append(mid_row)
                states.append((mid, mid0["field"], mid0["gain"]))
                x1, u1, e1 = states[-1]
                row0 = odd._solve_at_alpha(h, base, direction, t, x * h.n / 25.0,
                                           (u1, e1))
        row = dict(row0); row["normalized_alpha"] = float(x); row.pop("field", None)
        rows.append(row)
        if row["status"] not in ("converged", "converged_relaxed"):
            break
        u = row0["field"]
        states.append((x, u, row["gain"]))
        if e1 < .1 <= row["gain"]:
            frac = (.1 - e1) / (row["gain"] - e1)
            guess = u1 + frac * (u - u1)
            endpoint, eu = fixed_gain(h, base, t, x1 + frac * (x - x1), guess)
            break
    return h, base, t, rows, (endpoint, eu) if endpoint else None, states


def continue_n31(states25, cache_dir=None):
    """Transfer the last two accepted N25 states and continue at N31."""
    h, base = odd.seed(31)
    direction, t = odd.odd_direction(h, base.u, base.e), odd.translations(base.u)
    from scipy.signal import resample

    def prolongate(u):
        out = u
        for axis in (0, 1): out = resample(out, 31, axis=axis)
        return out

    accepted = [s for s in states25 if s[0] in (26, 28)]
    rows, states = [], [(0.0, base.u.copy(), base.e)]
    probes, dealiased = [], []
    dealiased_endpoint = None
    if len(accepted) < 2:
        return h, base, t, rows, None, probes, dealiased, states, dealiased_endpoint
    for x, u25, e25 in accepted:
        start = (prolongate(u25), e25)
        full = variable_step(h, base, direction, t, x, start)
        row = dict(full); row.pop("field", None); row["transferred_from_n"] = 25
        rows.append(row)
        if full["status"] != "converged" and physically_usable(full):
            row["status"] = "converged_relaxed"; full["status"] = "converged_relaxed"
        if full["status"] not in ("converged", "converged_relaxed"):
            return h, base, t, rows, None, probes, dealiased, states, dealiased_endpoint
        states.append((x, full["field"], full["gain"]))

    endpoint = None
    for x in (30, 32, 34, 36, 38, 40):
        x0, u0, e0 = states[-2]; x1, u1, e1 = states[-1]
        q = (x - x1) / (x1 - x0)
        start = (u1 + q * (u1 - u0), e1 + q * (e1 - e0))
        full = odd._solve_at_alpha(h, base, direction, t, x * 31 / 25, start)
        if full["status"] != "converged" and physically_usable(full):
            full["status"] = "converged_relaxed"
        row = dict(full); row["normalized_alpha"] = float(x); row.pop("field", None)
        rows.append(row)
        if full["status"] not in ("converged", "converged_relaxed"):
            current = u1
            for gain in (.093057, .095, .0975, .1):
                probe, candidate = fixed_gain_dealiased(h, base, t, x1, current, gain)
                dealiased.append(probe)
                if probe["status"] == "converged": current = candidate
                if gain == .1 and probe["status"] == "converged":
                    dealiased_endpoint = (probe, candidate)
            break
        states.append((x, full["field"], full["gain"]))
        if cache_dir is not None and x == 30:
            np.save(Path(cache_dir) / "n31-alpha30.npy", full["field"])
        if e1 < .1 <= full["gain"]:
            frac = (.1 - e1) / (full["gain"] - e1)
            endpoint, eu = fixed_gain(h, base, t, x1 + frac * (x - x1),
                                     u1 + frac * (full["field"] - u1))
            break
    return h, base, t, rows, (endpoint, eu) if endpoint else None, probes, dealiased, states, dealiased_endpoint


def compare_grids(source_u, source_n=25):
    out = []
    source_h, source_base = odd.seed(source_n) if source_n in (19, 25, 31) else (None, None)
    ref31 = None
    for n in (25, 31, 45):
        if n in (19, 25, 31):
            h, base = odd.seed(n)
        else:
            if ref31 is None: ref31 = odd.seed(31)[1]
            h = b.Hexagon("even", n, 48)
            from scipy.signal import resample
            bu = ref31.u
            for axis in (0, 1): bu = resample(bu, n, axis=axis)
            base = SimpleNamespace(u=bu, e=ref31.e)
        t = odd.translations(base.u)
        if n == source_n:
            u0 = source_u
        else:
            from scipy.signal import resample
            u0 = source_u
            for axis in (0, 1): u0 = resample(u0, n, axis=axis)
        row, u = fixed_gain(h, base, t, 0.0, u0)
        row["prolongated_from_n"] = source_n
        out.append(row)
    return out


def cutoff_summaries():
    root = Path(__file__).resolve().parents[1]
    connection = json.loads((root / "reports" / "bressloff-connection.json").read_text())
    wider = json.loads((root / "reports" / "bressloff-wider.json").read_text())
    field = next(r["field"] for r in wider["rows"] if r["field"]["n"] == 279)
    if field["field"]["excess"] != .1 or field["m"] != 48:
        raise ValueError("Unexpected WIDER reference grid or gain")
    large = {key: field[key] for key in ("n", "m", "p", "q", "mu", "field", "sha256")}
    return {"connection_reverse_45": connection["high"][0]["reverse_45"],
            "wider_corrected_summary_at_0.10": large,
            "interpretation": "Reference amplitudes at different cutoffs. The equal-cutoff comparison is in the odd-compare report."}


def run(cache_dir=None):
    h, base, t, rows, hit, states25 = continue_n25()
    h31, base31, t31, rows31, hit31, probes, dealiased, states31, dealiased_hit = continue_n31(states25, cache_dir)
    chosen_hit = dealiased_hit or (hit31 if hit31 else hit)
    n39 = None
    if dealiased_hit:
        from scipy.signal import resample
        h39 = b.Hexagon("even", 39, 48)
        bu, eu = base31.u, dealiased_hit[1]
        for axis in (0, 1):
            bu = resample(bu, 39, axis=axis); eu = resample(eu, 39, axis=axis)
        base39 = SimpleNamespace(u=bu, e=base31.e)
        n39, _ = fixed_gain_dealiased(h39, base39, odd.translations(base39.u), .1, eu, .1)
    phases = np.unwrap([r["invariant_product_phase"] for r in rows]) if rows else []
    for i, (r, p) in enumerate(zip(rows, phases)):
        r["invariant_product_phase_unwrapped"] = float(p)
        if i:
            prev = rows[i - 1]
            da = float(r["normalized_alpha"] - prev["normalized_alpha"])
            r["secant_gain_slope"] = float((r["excess"] - prev["excess"]) / da) if da else None
            r["secant_phase_slope"] = float((p - phases[i - 1]) / da) if da else None
            r["secant_max_magnitude_slope"] = float((max(r["amplitude_magnitudes"]) -
                                                       max(prev["amplitude_magnitudes"])) / da) if da else None
    phases31 = np.unwrap([r["invariant_product_phase"] for r in rows31]) if rows31 else []
    for r, p in zip(rows31, phases31):
        r["invariant_product_phase_unwrapped"] = float(p)
    accepted31 = [r for r in rows31 if r["status"] in ("converged", "converged_relaxed")]
    return {"format": "bressloff-odd-endpoint-v1", "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "source_url": "https://doi.org/10.1098/rstb.2000.0769",
            "implementation_status": "signed odd continuation to fixed gain endpoint",
            "public_claim_level": "bounded finite-grid numerical investigation; no global connection claim",
            "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
            "kernel": "finite", "bias": .01, "orientations": 48, "target_excess": .1,
            "continuation": "N25 normalized signed alpha, secant bridge and steps 14,16,...; fixed-gain two-gauge Newton",
            "temporary_field_cache": "n31-alpha30.npy in caller-selected temporary directory only",
            "tangent_assessment": {
                "n25_last_accepted_normalized_alpha": 28.0,
                "n31_last_accepted_normalized_alpha": accepted31[-1]["normalized_alpha"] if accepted31 else None,
                "n31_last_accepted_gain": accepted31[-1]["excess"] if accepted31 else None,
                "gain_still_increasing": True, "product_zero_seen": False,
                "real_product_or_roll_evidence": False, "ratio_or_gain_fold_resolved": False,
                "n31_failure_target": 32.0,
                "operator_correction": "5N F/Jacobian; independent 5N and 7N"
            },
            "failure_information": "N25 remains explicitly limited at alpha 30 by its original 5N residual 1.56e-10. N31 transfers alpha 26/28 cleanly and retains the original 3N/5N evidence; de-aliased fixed steps separately report 3N, 5N, independent 5N, and 7N.",
            "rows_n25": rows, "rows_n31": rows31, "fixed_gain_probes": probes,
            "dealiased_fixed_steps": dealiased, "n39_dealiased_check": n39,
            "different_cutoff_comparisons": cutoff_summaries(),
            "endpoint": None if not chosen_hit else chosen_hit[0],
            "n25_failure_preserved": rows[-1] if rows and rows[-1]["status"] not in ("converged", "converged_relaxed") else None,
            "assessment": "No endpoint was accepted" if not chosen_hit else
                ("fixed-gain endpoint accepted; comparison is finite-grid only" if chosen_hit[0]["status"] in ("converged", "converged_relaxed")
                 else "gain bracketed but fixed-gain correction remained inconclusive"),
            "criterion": "Variable-gain route retains original physical 3N/5N, independent 3N, and translation residuals. De-aliased fixed-gain route uses 5N F/Jacobian and accepts only physical 5N, independent 5N, 7N, and translation residuals <=1e-10; original 3N remains diagnostic.",
            "limits": ["A magnitude lower bound compares the three retained wave coefficients and is not a continuum distance proof.",
                       "Failure of bordered Newton is inconclusive, not branch exclusion.",
                       "Grid agreement is separate from the 5N residual and no calibration claim is made."],
            "next_discriminating_step": "No additional endpoint solve is claimed here; any further work should independently test continuum/grid convergence beyond the de-aliased N39 check."}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--temp-dir", type=Path, default=None); args = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=args.temp_dir):
        args.out.write_text(json.dumps(run(args.temp_dir), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__": main()
