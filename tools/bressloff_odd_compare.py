"""Independent same-gain comparison of the odd and reverse-45 states."""
import argparse
import json
import os
import tempfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, gmres

import bressloff_connection as connection
import bressloff_odd_endpoint as endpoint
import bressloff_odd_switch as switch
from bressloff_beyond import Solver, interpolate
from bressloff_oversample import Padded, b, independent_rhs


TARGETS = ((.06, 22.), (.08, 26.), (.10, 28.))
STRICT_TOL = 1.5e-12
RELAXED_TOL = 1.e-10
EXPECTED_ODD_PHASE = -1.578
MIN_BRANCH_MAGNITUDE = .05


def amplitudes(h, u):
    """Fourier coefficients using the retained-wave normalization 1/(N*N*m)."""
    return h.waves.conj() @ u.ravel() / u.size


def invariant_phase(values):
    return float(np.angle(np.prod(np.asarray(values, dtype=complex))))


def sorted_magnitudes(values):
    return np.sort(np.abs(np.asarray(values, dtype=complex)))


def magnitude_lower_bound(odd, reference, reference_rms):
    delta = np.asarray(odd) - np.asarray(reference)
    return float(np.sqrt(2.) * np.linalg.norm(delta) / reference_rms)


def fourier_shift(u, shift):
    n = u.shape[0]
    k = np.fft.fftfreq(n) * n
    phase = np.exp(1j*(k[:, None]*shift[0] + k[None, :]*shift[1]))
    return np.fft.ifft2(np.fft.fft2(u, axes=(0, 1), norm="forward") * phase[:, :, None],
                        axes=(0, 1), norm="forward").real


def optimized_distance(u, reference, h):
    waves = switch._reciprocal_wave_vectors(h)
    phase = np.angle(amplitudes(h, u)[:2] / amplitudes(h, reference)[:2])
    initial = np.linalg.lstsq(waves[:2], phase, rcond=None)[0]
    def objective(shift):
        delta = u-fourier_shift(reference, shift)
        return float(np.mean(delta*delta))
    fit = minimize(objective, initial, method="Nelder-Mead",
                   options={"maxiter": 120, "xatol": 1.e-11, "fatol": 1.e-24})
    return {"shift": [float(x) for x in fit.x],
            "relative_distance": float(np.sqrt(fit.fun)/np.sqrt(np.mean(reference*reference))),
            "success": bool(fit.success)}


def fixed_gain_correct(h, initial, excess, max_newton=12):
    """Correct a general transferred field at fixed gain with two gauges."""
    a = Padded(h, 3*h.n, excess)
    u = np.asarray(initial, dtype=float).copy()
    raw_t = switch._translations(u)
    t, _ = np.linalg.qr(raw_t)
    t = t[:, :2]
    history, codes = [], []
    failure_reason = None
    for _ in range(max_newton):
        response, slope = b.response(a.lift(u), h.bias)
        residual = a.rhs(u)
        gauges = t.T @ (u.ravel()-initial.ravel())
        merit = max(float(np.max(np.abs(residual))), float(np.max(np.abs(gauges))))
        history.append(merit)
        if merit < 2.e-14:
            break
        def action(z):
            du = z[:-2].reshape(u.shape)
            field = a.derivative(du, slope).ravel() + t @ z[-2:]
            return np.r_[field, t.T @ du.ravel()]
        op = LinearOperator((u.size+2, u.size+2), matvec=action, dtype=float)
        pre_field = Solver(h).preconditioner(a.mu, slope)
        pre = LinearOperator((u.size+2, u.size+2),
                             matvec=lambda z: np.r_[-pre_field @ z[:-2], z[-2:]], dtype=float)
        step, code = gmres(op, np.r_[-residual.ravel(), -gauges], M=pre,
                           rtol=2.e-11, atol=2.e-14, restart=60, maxiter=8)
        codes.append(int(code))
        if code:
            failure_reason = f"gmres_exit_{code}"
            break
        u += step[:-2].reshape(u.shape)
    a5 = Padded(h, 5*h.n, excess)
    final = float(np.max(np.abs(a.rhs(u))))
    refined = float(np.max(np.abs(a5.rhs(u))))
    independent = float(np.max(np.abs(independent_rhs(a, u))))
    gauges = float(np.max(np.abs(t.T @ (u.ravel()-initial.ravel()))))
    worst = max(final, refined, independent, gauges)
    if worst < STRICT_TOL:
        status = "converged"
    elif worst <= RELAXED_TOL:
        status = "converged_relaxed"
    else:
        status = "inconclusive_failure"
    return {"status": status, "iterations": len(history), "residual_history": history,
            "gmres_codes": codes, "residual_3n": final, "residual_5n": refined,
            "independent_residual_3n": independent, "translation_gauge_residual": gauges,
            "failure_reason": failure_reason, "field": u}


def reconstruct_odd_states(targets):
    """Reuse the endpoint study's one stored-state N25 reconstruction."""
    h, _base, _translations, rows, _endpoint, stored = endpoint.continue_n25()
    row_status = {float(row["normalized_alpha"]): row["status"] for row in rows
                  if "normalized_alpha" in row}
    states = {}
    for alpha, field, gain in stored:
        if float(alpha) in targets:
            if not np.all(np.isfinite(field)) or np.linalg.norm(field) == 0.0:
                raise ArithmeticError(f"invalid stored N25 seed at alpha {alpha}")
            states[float(alpha)] = (field.copy(), float(gain),
                                    row_status.get(float(alpha), "stored_endpoint"))
    failures = [{"alpha": float(alpha), "status": status} for alpha, status in row_status.items()
                if alpha >= min(targets) and status not in ("converged", "converged_relaxed")
                and alpha not in states]
    return h, states, failures


def gain_path(h, field, start_gain, target):
    """Use small fixed-gain steps so a transferred state is never a lone solve."""
    count = max(1, int(np.ceil(abs(target-start_gain)/.001)))
    gains = np.linspace(start_gain, target, count+1)[1:]
    current = field
    records = []
    for gain in gains:
        result = fixed_gain_correct(h, current, float(gain))
        result["requested_excess"] = float(gain)
        branch_amps = amplitudes(h, result["field"])
        branch_min = float(np.min(np.abs(branch_amps)))
        branch_phase = invariant_phase(branch_amps)
        phase_error = float(np.angle(np.exp(1j*(branch_phase-EXPECTED_ODD_PHASE))))
        result["branch_min_magnitude"] = branch_min
        result["branch_invariant_phase"] = branch_phase
        result["branch_phase_error"] = phase_error
        current = result["field"]
        if not (branch_min >= MIN_BRANCH_MAGNITUDE and abs(phase_error) <= .35):
            result["status"] = "branch_identity_failure"
            result["failure_reason"] = "odd branch guard: roll-like magnitude or phase"
        records.append({k: v for k, v in result.items() if k != "field"})
        if result["status"] not in ("converged", "converged_relaxed"):
            break
    return result, records


def field_metrics(h, u, report_row, reference_u=None):
    amps = amplitudes(h, u)
    a3 = Padded(h, 3*h.n, report_row["excess"])
    a5 = Padded(h, 5*h.n, report_row["excess"])
    result = {
        "amplitudes_complex": [[float(z.real), float(z.imag)] for z in amps],
        "amplitude_magnitudes_sorted": sorted_magnitudes(amps).tolist(),
        "invariant_product_phase": invariant_phase(amps),
        "residual_3n": float(np.max(np.abs(a3.rhs(u)))),
        "residual_5n": float(np.max(np.abs(a5.rhs(u)))),
        "independent_residual_3n": float(np.max(np.abs(independent_rhs(a3, u)))),
        "rms": float(np.sqrt(np.mean(u*u))),
    }
    if reference_u is not None:
        ref_amps = amplitudes(h, reference_u)
        result.update({
            "phase_difference_wrapped": float(np.angle(np.exp(1j*(result["invariant_product_phase"]-
                                                                      invariant_phase(ref_amps))))),
            "sorted_magnitude_delta": (sorted_magnitudes(amps)-sorted_magnitudes(ref_amps)).tolist(),
            "projector_relative_lower_bound": magnitude_lower_bound(
                sorted_magnitudes(amps), sorted_magnitudes(ref_amps), report_row["rms"]),
            "optimized_torus_distance": optimized_distance(u, reference_u, h),
        })
    return result


def compare_target(target, seed_alpha, h25, states, folder, archive):
    if float(seed_alpha) not in states:
        return {"target_excess": target, "seed_alpha_n25": seed_alpha,
                "status": "unresolved_n25_seed", "same_gain": False,
                "same_resolution": True, "seed_failure": True}
    seed_field, seed_gain, seed_status = states[float(seed_alpha)]
    h45 = b.Hexagon("even", 45, 48)
    transferred = interpolate(seed_field, h45.mode.shape)
    odd, gain_history = gain_path(h45, transferred, seed_gain, target)
    index = connection.LEVELS.index(float(target))
    reverse = connection.load_high(None, folder, 45, index, "reverse")
    ref = archive["high"][index]["reverse_45"]
    if abs(float(ref["excess"])-target) > 1.e-14:
        raise ValueError(f"archive excess mismatch at index {index}: {ref['excess']} != {target}")
    attained = float(odd["requested_excess"])
    matched = abs(attained-target) <= 1.e-12 and odd["status"] in ("converged", "converged_relaxed")
    report_row = {"excess": attained, "rms": ref["rms"]}
    odd_public = {k: v for k, v in odd.items() if k != "field"}
    row = {"target_excess": target, "attained_excess": attained,
           "seed_alpha_n25": seed_alpha,
           "status": odd["status"], "same_gain": matched, "same_resolution": True,
           "seed_status": seed_status, "seed_gain": seed_gain,
           "seed_field_norm": float(np.linalg.norm(seed_field)),
           "seed_projection_finite_nonzero": bool(np.all(np.isfinite(seed_field)) and
                                                    np.linalg.norm(seed_field) > 0.0),
           "gain_history": gain_history,
           "odd": odd_public,
           "odd_metrics": field_metrics(h45, odd["field"], report_row, reverse if matched else None),
           "reverse_report": ref,
           "reverse_loaded_metrics": field_metrics(h45, reverse, ref)}
    measured = connection.measure(h45, reverse, target)
    row["reverse_archive_match"] = {
        "x_signed_delta": float(measured["x"]-ref["x"]),
        "y_signed_delta": float(measured["y"]-ref["y"]),
        "z_signed_delta": float(measured["z"]-ref["z"]),
        "observed_yz_sign": int(measured["yz_sign"]),
        "archive_yz_sign": int(ref["yz_sign"]),
        "residual": float(np.max(np.abs(Padded(h45,135,target).rhs(reverse))))}
    if (measured["yz_sign"] != ref["yz_sign"] or
            any(abs(measured[key]-ref[key]) > 1e-10 for key in ("x", "y", "z", "rms")) or
            not all(row["reverse_loaded_metrics"][k] <= 1e-10 for k in
                    ("residual_3n", "independent_residual_3n", "residual_5n"))):
        raise ValueError(f"Unverified reverse reference at {target}")
    row["branch_identity_guard"] = {
        "minimum_allowed_magnitude": MIN_BRANCH_MAGNITUDE,
        "expected_invariant_phase": EXPECTED_ODD_PHASE,
        "phase_tolerance": .35,
        "final_min_magnitude": odd.get("branch_min_magnitude"),
        "final_invariant_phase": odd.get("branch_invariant_phase"),
        "passed": odd["status"] not in ("branch_identity_failure",),
    }
    return row


def assemble(rows):
    return {
        "format": "bressloff-odd-compare-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "implementation_status": "independent same-gain same-resolution odd/reverse-45 comparison",
        "public_claim_level": "bounded finite-grid comparison; no later-connection exclusion claim",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "kernel": "finite", "bias": .01, "orientations": 48, "retained_grid": 45,
        "targets": [.06, .08, .10], "rows": rows,
        "n25_reconstruction": "bressloff_odd_endpoint.continue_n25 stored fields; no harmonic seed",
        "seed_acceptance": "endpoint study's prior 1e-10 physical checks; later alpha-30 failure retained",
        "n45_gain_steps": "maximum step 0.001 with two translation gauges",
        "normalization": "wave coefficients are h.waves.conj() @ u.ravel() / u.size; lower bound is sqrt(2)*sorted-magnitude delta/reference rms",
        "limits": ["Projector lower bound is not an attained distance; optimized torus distance is an upper comparison.",
                   "3N and 5N residuals are finite response-grid checks, not continuum convergence.",
                   "Solver failure is unresolved numerically and is not branch exclusion."],
        "next_discriminating_step": "If the odd and reverse families remain separated at exact same gain, independently continue the N45 odd state in gain with saved fields and compare phase/gain through the nearest admissible fold; do not infer a global disconnection from this comparison."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--connection-folder", type=Path, required=True,
                        help="read-only Figure38-connection folder")
    args = parser.parse_args()
    pause = os.environ.get("BRESSLOFF_PAUSE_MARKER")
    if pause and Path(pause).exists():
        raise SystemExit("pause marker present; refusing to launch")
    archive = json.loads((b.ROOT/"reports/bressloff-connection.json").read_bytes())
    with tempfile.TemporaryDirectory(prefix="bressloff-odd-compare-"):
        h25, states, path_failures = reconstruct_odd_states((22., 26., 28.))
        rows = [compare_target(target, alpha, h25, states, args.connection_folder, archive)
                for target, alpha in ((.10, 28.), (.08, 26.), (.06, 22.))]
    report = assemble(rows)
    report["n25_path_failures"] = path_failures
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
