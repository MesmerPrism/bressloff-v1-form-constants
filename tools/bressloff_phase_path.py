"""Bounded continuation of the odd-switch seed in invariant triad phase."""
import argparse
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.sparse.linalg import LinearOperator, gmres

import bressloff_connection as cn
import bressloff_odd_switch as odd_switch
import bressloff_roll_bridge as rb
import bressloff_triad as triad
from bressloff_oversample import Padded, b, independent_rhs
import bressloff_sectors as sectors
from bressloff_beyond import Solver


SOURCE_URL = "https://doi.org/10.1098/rstb.2000.0769"
PHASE_TOL = 1.e-10
PAUSE_MARKER = "BRESSLOFF_PAUSE_MARKER"


def reciprocal_wave_vectors(h):
    vectors = []
    for wave in h.waves:
        spatial = wave.reshape(h.mode.shape)[:, :, 0]
        spectrum = fft2(spatial, norm="forward")
        i, j = np.unravel_index(np.argmax(abs(spectrum)), spectrum.shape)
        vectors.append([np.fft.fftfreq(h.n)[i]*h.n,
                        np.fft.fftfreq(h.n)[j]*h.n])
    vectors = np.asarray(vectors, dtype=float)
    if vectors.shape != (3, 2) or not np.allclose(vectors.sum(axis=0), 0.):
        raise ArithmeticError("wave basis is not a reciprocal triad")
    return vectors


def complex_amplitudes(h, u):
    u = np.asarray(u, dtype=float)
    if u.shape != h.mode.shape:
        raise ValueError("field shape does not match model")
    return h.waves.conj() @ u.ravel() / u.size


def fourier_shift(u, shift):
    u = np.asarray(u, dtype=float)
    if u.ndim != 3 or u.shape[0] != u.shape[1] or len(shift) != 2:
        raise ValueError("expected a square physical field and two shifts")
    n = u.shape[0]
    k = np.fft.fftfreq(n)*n
    multiplier = np.exp(1j*(k[:, None]*shift[0] + k[None, :]*shift[1]))
    return ifft2(fft2(u, axes=(0, 1), norm="forward")*multiplier[:, :, None],
                 axes=(0, 1), norm="forward").real


def invariant_phase(h, u):
    return invariant_product_phase(complex_amplitudes(h, u))


def invariant_product_phase(amplitudes):
    """Return the translation-invariant phase of the complex triad product."""
    return float(np.angle(np.prod(np.asarray(amplitudes, dtype=complex))))


def secant_predictor(old, old_target, current, current_target, target):
    """Predict a state at the next phase from two distinct corrected states."""
    if current_target == old_target:
        raise ValueError("secant predictor needs distinct phase targets")
    scale = (target - current_target) / (current_target - old_target)
    return (current["u"] + scale * (current["u"] - old["u"]),
            current["gain_excess"] + scale * (current["gain_excess"] - old["gain_excess"]))


def wrap_near(angle, reference):
    return float(reference + (angle-reference+np.pi) % (2*np.pi)-np.pi)


def _phase_terms(h, u, target):
    amps = complex_amplitudes(h, u)
    factors = (1., 1., np.exp(-1j*target))
    return tuple((complex(f)*amps[j] for j, f in ((1, factors[0]),
                                                   (2, factors[1]),
                                                   (0, factors[2]))))


def phase_constraints(h, u, target):
    """Three dimensionless exact phase residuals, normalized by |A_j|."""
    return np.asarray([z.imag / abs(z) for z in _phase_terms(h, u, target)], dtype=float)


def phase_rows(h, u, target):
    """Jacobian of normalized phase constraints with respect to real field values."""
    rows = []
    for z, j, factor in zip(_phase_terms(h, u, target),
                            (1, 2, 0), (1., 1., np.exp(-1j*target))):
        coeff = factor*h.waves[j].conj()/u.size
        radius = abs(z)
        rows.append((np.imag(coeff)/radius - z.imag*np.real(np.conj(z)*coeff)/radius**3).real)
    return np.asarray(rows)


def phase_jacobian_error(h, u, target, perturbation, epsilon=1.e-7):
    rows = phase_rows(h, u, target)
    numerical = (phase_constraints(h, u + epsilon*perturbation, target) -
                 phase_constraints(h, u - epsilon*perturbation, target))/(2*epsilon)
    return float(np.max(abs(numerical - rows@perturbation.ravel())))


def border_dimension(field_size):
    return int(field_size + 3)


def align_seed_phases(h, u):
    """Translate a seed so A2 and A3 are real positive before continuation."""
    amps = complex_amplitudes(h, u)
    vectors = reciprocal_wave_vectors(h)
    shift = np.linalg.solve(vectors[1:3], -np.angle(amps[1:3]))
    aligned = fourier_shift(u, shift)
    final = complex_amplitudes(h, aligned)
    if min(final[1].real, final[2].real) <= 0 or max(abs(final[1].imag), abs(final[2].imag)) > 1.e-9:
        raise ArithmeticError("seed translation did not produce positive real A2,A3")
    return aligned, shift


def physical_adjoint(a, slope, z):
    return a.mu*a.project(slope*a.kernel(a.lift(z))) - z


def reciprocal_translation_tangents(u):
    n = u.shape[0]
    k = np.fft.fftfreq(n)*n
    uh = fft2(u, axes=(0, 1), norm="forward")
    tx = ifft2(1j*k[:, None, None]*uh, axes=(0, 1), norm="forward").real
    ty = ifft2(1j*k[None, :, None]*uh, axes=(0, 1), norm="forward").real
    return tx, ty


def continuation_step(h, u, gain_excess, target, predictor=None,
                      max_newton=10, gmres_cycles=8):
    """Correct F(u,e)=0 and three phase conditions at fixed target phase."""
    if predictor is not None:
        u = predictor[0].copy()
        gain_excess = float(predictor[1])
    a = Padded(h, 3*h.n, gain_excess)
    history = []
    codes = []
    tx, ty = reciprocal_translation_tangents(u)
    translation_columns, _ = np.linalg.qr(np.column_stack((tx.ravel(), ty.ravel())))
    gmres_codes = []
    linear_residuals = []
    phase_rank = []
    for _ in range(max_newton):
        a = Padded(h, 3*h.n, gain_excess)
        residual = a.rhs(u)
        gauges = phase_constraints(h, u, target)
        merit = max(float(abs(residual).max()), float(abs(gauges).max()))
        history.append(merit)
        if float(abs(residual).max()) < 2.e-13 and float(abs(gauges).max()) < PHASE_TOL:
            break
        rows = phase_rows(h, u, target)
        response, slope = b.response(a.lift(u), h.bias)
        gain_column = h.c["critical_mu"]*a.native(response)
        solver = Solver(h)
        pre_field = solver.preconditioner(a.mu, slope)
        size = u.size

        def action(v):
            du = v[:-3].reshape(u.shape)
            de, lx, ly = v[-3:]
            # Translation columns border the field equations; phase rows border
            # the field unknowns. The three scalar unknowns are (gain, tx, ty).
            top = a.derivative(du, slope) + gain_column*de
            top = top + translation_columns[:, 0].reshape(u.shape)*lx
            top = top + translation_columns[:, 1].reshape(u.shape)*ly
            return np.r_[top.ravel(), rows@du.ravel()]

        op = LinearOperator((size+3, size+3), matvec=action, dtype=float)
        pre_field = Solver(h).preconditioner(a.mu, slope)
        pre = LinearOperator((size+3, size+3),
                             matvec=lambda v: np.r_[-pre_field @ v[:-3], v[-3:]],
                             dtype=float)
        rhs = np.r_[-residual.ravel(), -gauges]
        gmres_history = []
        step, code = gmres(op, rhs, M=pre, rtol=2.e-12, atol=2.e-14,
                           restart=60, maxiter=gmres_cycles,
                           callback=gmres_history.append, callback_type="pr_norm")
        linear_residual = float(np.linalg.norm(action(step) - rhs, ord=np.inf))
        gmres_codes.append(int(code))
        linear_residuals.append(linear_residual)
        phase_rank.append(float(np.linalg.svd(rows @ translation_columns,
                                              compute_uv=False)[-1]))
        if code or not np.isfinite(linear_residual) or linear_residual > 5.e-10:
            return None, {"history": history, "gmres_codes": gmres_codes,
                          "linear_residuals": linear_residuals,
                          "phase_translation_rank_min": min(phase_rank),
                          "failure": "gmres_no_convergence"}
        accepted = False
        old = merit
        for damping in (1., .5, .25, .125, .0625):
            trial_u = u + damping*step[:-3].reshape(u.shape)
            trial_e = gain_excess + damping*step[-3]
            trial_a = Padded(h, 3*h.n, trial_e)
            trial_merit = max(float(abs(trial_a.rhs(trial_u)).max()),
                              float(abs(phase_constraints(h, trial_u, target)).max()))
            if np.isfinite(trial_merit) and trial_merit < old:
                u, gain_excess, accepted = trial_u, trial_e, True
                break
        if not accepted:
            return None, {"history": history, "gmres_codes": gmres_codes,
                          "linear_residuals": linear_residuals,
                          "failure": "line_search"}
    final = Padded(h, 3*h.n, gain_excess)
    refined = Padded(h, 5*h.n, gain_excess)
    residual3 = float(abs(final.rhs(u)).max())
    residual5 = float(abs(refined.rhs(u)).max())
    gauges = phase_constraints(h, u, target)
    amps = complex_amplitudes(h, u)
    sign = float(np.real(np.exp(-1j*target)*amps[0]))
    ok = (residual3 < 1.e-12 and residual5 < 1.e-12 and
          float(abs(gauges).max()) < 1.e-10 and np.min(abs(amps)) > 1.e-10 and sign > 0.)
    return {"u": u, "gain_excess": float(gain_excess)}, {
        "history": history, "gmres_codes": gmres_codes, "linear_residuals": linear_residuals,
        "phase_translation_rank_min": min(phase_rank) if phase_rank else float("nan"),
        "residual_5n": residual5, "independent_residual": float(abs(independent_rhs(final, u)).max()),
        "gauge_residual_inf": float(abs(gauges).max()), "amplitudes": amps,
        "amplitude_min": float(np.min(abs(amps))),
        "target_phase": float(target), "recovered_phase": invariant_phase(h, u),
        "phase_error": wrap_near(invariant_phase(h, u), target)-target,
        "rotated_first_amplitude_sign": sign, "all_amplitudes_nonzero": bool(np.min(abs(amps)) > 1.e-10),
        "converged": bool(ok), "failure": None if ok else "residual_or_gauge_or_sign_check",
    }


def crossing_seed(h):
    """Reconstruct the documented odd-zero stationary seed without saved arrays."""
    path, _ = rb._anchor(h)
    for y in (.004, .008, .01, .0128):
        path.append(cn.through(h, path[-2], path[-1], np.array([0., 1.]), y))
    left, right = path[-2], path[-1]
    for _ in range(7):
        y = .5*(left.y+right.y)
        mid = cn.through(h, left, right, np.array([0., 1.]), y)
        row = odd_switch._odd_pair(h, mid.u, mid.e)[0]["rate"]
        if row > 0.:
            left = mid
        else:
            right = mid
    y = (left.y+right.y)/2
    return cn.through(h, left, right, np.array([0., 1.]), y)


def make_seed(h, alpha=.05):
    base = crossing_seed(h)
    seed = odd_switch.switch(h, base, alpha, iterations=20)
    if seed["field"] is None or seed["status"] == "unresolved_switch":
        raise ArithmeticError("odd-switch seed did not converge")
    aligned, shift = align_seed_phases(h, seed["field"])
    if invariant_phase(h, aligned) > 0.0:
        aligned = aligned[::-1, ::-1, :]
        aligned, inversion_shift = align_seed_phases(h, aligned)
    else:
        inversion_shift = (0.0, 0.0)
    return {"u": aligned, "gain_excess": seed["excess"],
            "base": base, "seed_metrics": seed}


def metrics(h, state, target, base=None):
    u, e = state["u"], state["gain_excess"]
    a = complex_amplitudes(h, u)
    row = {"target_phase": float(target), "recovered_phase": invariant_phase(h, u),
           "gain_excess": float(e), "amplitudes_complex": [[float(x.real), float(x.imag)] for x in a],
           "amplitude_moduli": [float(abs(x)) for x in a],
           "product_modulus": float(abs(np.prod(a))),
           "phase_error": wrap_near(invariant_phase(h, u), target)-target,
           "all_amplitudes_nonzero": bool(np.min(abs(a)) > 1.e-10),
           "residual_3n": float(abs(Padded(h, 3*h.n, e).rhs(u)).max()),
           "residual_5n": float(abs(Padded(h, 5*h.n, e).rhs(u)).max()),
           "independent_residual": float(abs(independent_rhs(Padded(h, 3*h.n, e), u)).max()),
           "rotated_first_amplitude_sign": float(np.real(np.exp(-1j*target)*a[0]))}
    if base is not None:
        row["distance_to_base_mod_translation"] = float(odd_switch.translation_distance(u, base.u, h=h))
        row["inversion_odd_distance"] = float(b.relative(u, b.even(u)))
    return row


def run(n=19, alpha=.05, target_schedule=None):
    h = b.Hexagon("even", n, 48)
    seed = make_seed(h, alpha)
    seed_phase = invariant_phase(h, seed["u"])
    targets = ([float(x) for x in target_schedule] if target_schedule is not None else
               [seed_phase, seed_phase+.005, -3.0, -2.8, -2.6, -2.4,
                -2.2, -2.0, -1.9391180944, -1.8, -1.5, -1.1, -.8, -.5, -.2, 0.0])
    targets = list(dict.fromkeys(round(x, 12) for x in targets))
    states = [{"u": seed["u"], "gain_excess": seed["gain_excess"]}]
    rows = [{"target_phase": seed_phase,
             "metrics": metrics(h, states[0], seed_phase, seed["base"]),
             "status": "seed", "iterations": seed["seed_metrics"]["iterations"]}]
    previous = None
    last_target = seed_phase
    for target in targets[1:]:
        current = states[-1]
        predictor = None
        if previous is not None:
            old_target, old_state = previous
            predictor = secant_predictor(old_state, old_target, current,
                                         last_target, target)
        result, info = continuation_step(h, current["u"], current["gain_excess"], target, predictor)
        row = {"target_phase": target, "status": "converged" if result and info["converged"] else "unresolved",
               **{k: v for k, v in info.items() if k != "amplitudes"},
               "metrics": metrics(h, result or current, target, seed["base"])}
        row["metrics"].update({k: row[k] for k in
                               ("phase_translation_rank_min", "linear_residuals") if k in row})
        rows.append(row)
        if result is None or not info["converged"]:
            break
        previous = (last_target, current)
        last_target = target
        states.append(result)
    return {"h": h, "seed": seed, "rows": rows, "states": states}


def assemble(run19, run25=None):
    rows = [{k: v for k, v in row.items() if k != "metrics"} | {"metrics": row["metrics"]}
            for row in run19["rows"]]
    if not rows or rows[0]["status"] != "seed":
        raise ValueError("missing path seed")
    for row in rows:
        m = row["metrics"]
        for key in ("target_phase", "recovered_phase", "gain_excess", "residual_3n",
                    "residual_5n", "independent_residual", "phase_error"):
            if not np.isfinite(m.get(key, np.nan)):
                raise ValueError("malformed phase-path metric")
        if row["status"] == "converged" and (m["residual_3n"] >= 1.e-12 or
                                               m["residual_5n"] >= 1.e-12 or
                                               not m["all_amplitudes_nonzero"]):
            raise ValueError("converged row failed residual guard")
    successful = [r for r in rows if r["status"] in ("seed", "converged")]
    endpoint = successful[-1]["metrics"] if successful else {}
    connection = {}
    odd_arc = {}
    odd_arc_path = Path(__file__).resolve().parents[1] / "reports" / "bressloff-odd-arc.json"
    phase_target = -1.9391180944
    n19_match = min((r for r in rows if r["status"] in ("seed", "converged")),
                    key=lambda r: abs(r["metrics"]["target_phase"] - phase_target), default=None)
    n25_rows = [] if not run25 else run25.get("rows", [])
    n25_match = min((r for r in n25_rows if r["status"] in ("seed", "converged")),
                    key=lambda r: abs(r["metrics"]["target_phase"] - phase_target), default=None)
    if odd_arc_path.exists():
        arc = json.loads(odd_arc_path.read_text(encoding="utf-8"))
        arc_rows = [r for r in arc.get("rows", []) if r.get("status") == "converged"]
        arc_match = min(arc_rows, key=lambda r: abs(r.get("invariant_product_phase_unwrapped", 9.) - phase_target), default=None)
        if arc_match is not None:
            odd_arc = {
                "reference": "reports/bressloff-odd-arc.json",
                "target_phase": phase_target,
                "odd_arc_phase": arc_match["invariant_product_phase_unwrapped"],
                "odd_arc_gain_excess": arc_match["gain"],
                "odd_arc_amplitude_magnitudes": arc_match["amplitude_magnitudes"],
                "n19_match": None if n19_match is None else n19_match["metrics"],
                "n25_match": None if n25_match is None else n25_match["metrics"],
                "n19_gain_difference": None if n19_match is None else n19_match["metrics"]["gain_excess"] - arc_match["gain"],
                "n25_gain_difference": None if n25_match is None else n25_match["metrics"]["gain_excess"] - arc_match["gain"],
            }
    connection_path = Path(__file__).resolve().parents[1] / "reports" / "bressloff-connection.json"
    if connection_path.exists():
        reference = json.loads(connection_path.read_text(encoding="utf-8"))["junction"]
        ref_gain = float(reference["hexagon"]["excess"])
        connection = {
            "reference": "reports/bressloff-connection.json junction.hexagon",
            "reference_gain_excess": ref_gain,
            "endpoint_gain_difference": float(endpoint.get("gain_excess", np.nan) - ref_gain),
            "equal_gain_match_within_1e-8": bool(abs(endpoint.get("gain_excess", np.inf) - ref_gain) < 1.e-8),
            "independent_equal_gain_field_check": "not available from the connection report; gain-only comparison",
        }
    return {
        "format": "bressloff-phase-path-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "source_url": SOURCE_URL,
        "implementation_status": "bounded square bordered-GMRES invariant-phase continuation from odd-switch seed",
        "public_claim_level": "sampled finite-grid connection diagnostic; no global branch claim",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "kernel": "finite", "bias": .01, "orientations": 48,
        "continuation_parameter": "unwrapped invariant triad phase in radians; conjugate seed selected when useful",
        "constraints": ["Im(A2)=0", "Im(A3)=0", "Im(exp(-i target_phase) A1)=0"],
        "n19": {"rows": rows, "successful_rows": sum(r["status"] in ("seed", "converged") for r in rows)},
        "n25": run25,
        "endpoint_verification": {
            "phase_zero_reached": bool(successful and abs(float(endpoint.get("target_phase", 1.0))) < 1.e-12),
            "endpoint": endpoint,
            "connection_equal_gain_check": connection,
        },
        "odd_arc_comparison": odd_arc,
        "historical_lsmr_context": "The prior draft stopped at LSMR code 7; that result is retained only as historical context and is not primary evidence here.",
        "conclusion": "Square bordered GMRES continuation is the primary route; any unresolved row is a numerical boundary, not a nonexistence result.",
        "next_discriminating_step": "Continue from the highest converged phase with adaptive <=0.005 rad steps, then compare N19/N25 full fields at equal gain against the CONNECTION hexagon junction.",
        "limits": ["A failed corrector is a numerical boundary, not branch exclusion",
                   "The phase path stops before singular phase-zero or vanishing-amplitude states",
                   "No continuum, global connectivity, or uniqueness claim"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--alpha", type=float, default=.05)
    args = cli.parse_args()
    pause = os.environ.get(PAUSE_MARKER)
    if pause and Path(pause).exists():
        raise SystemExit("pause marker present; refusing to launch")
    result19 = run(19, args.alpha)
    successful = [r for r in result19["rows"] if r["status"] in ("seed", "converged")]
    result25 = None
    if successful:
        target_schedule = [r["target_phase"] for r in result19["rows"]]
        trace25 = run(25, args.alpha, target_schedule=target_schedule)
        matched = trace25["rows"][-1]
        result25 = {"target_phase": matched["target_phase"], "status": matched["status"],
                    "info": {k: v for k, v in matched.items() if k not in ("metrics", "status", "target_phase")},
                    "metrics": matched["metrics"], "rows": trace25["rows"]}
    output = assemble(result19, result25)
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
