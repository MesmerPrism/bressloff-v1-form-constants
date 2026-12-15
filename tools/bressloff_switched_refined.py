"""Bounded 5N pseudo-arclength continuation of the switched N45 state."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

import bressloff_odd_switch as odd
from bressloff_oversample import Padded, b

N, M = 45, 48
BASE_GAIN = 0.10
PREVIOUS_GAIN = 0.09905394566997487
SCALE_GAIN = 0.01
DS = 0.10
MAX_STEPS = 5
NEWTON_TOL = 1.e-12
PHYSICAL_TOL = 1.e-10
EXPECTED_PHASE = -1.578


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def guard(h, field):
    amps = h.waves.conj() @ field.ravel() / field.size
    phase = float(np.angle(np.prod(amps)))
    phase_error = float(np.angle(np.exp(1j * (phase - EXPECTED_PHASE))))
    return {"minimum_magnitude": float(np.min(abs(amps))),
            "invariant_phase": phase, "phase_error": phase_error,
            "passed": bool(np.min(abs(amps)) >= .05 and abs(phase_error) <= .35)}


def residuals(h, field, excess):
    rows = {}
    for factor in (3, 5, 7):
        rows[f"residual_{factor}n"] = float(np.max(np.abs(Padded(h, factor*h.n, excess).rhs(field))))
    return rows


def tangent(endpoint, previous, endpoint_gain=BASE_GAIN, previous_gain=PREVIOUS_GAIN):
    rms = max(float(np.sqrt(np.mean(endpoint * endpoint))), 1.e-12)
    du, de = endpoint - previous, endpoint_gain - previous_gain
    norm = float(np.sqrt(np.mean(du * du) / (rms*rms) + (de/SCALE_GAIN)**2))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("degenerate secant tangent")
    return du / norm, de / norm


def correct(h, predictor, predictor_gain, previous, previous_gain, direction, ds,
            max_newton=14):
    """Correct F(u,e)=0 with 5N Jacobian, two gauges and an arclength plane."""
    u, excess = predictor.copy(), float(predictor_gain)
    translations = odd._translations(predictor)
    tu, te = direction
    history, codes = [], []
    rms = max(float(np.sqrt(np.mean(previous*previous))), 1.e-12)
    for _ in range(max_newton):
        a = Padded(h, 5*h.n, excess)
        response, slope = b.response(a.lift(u), h.bias)
        f = a.rhs(u)
        gauge = translations.T @ (u.ravel() - predictor.ravel())
        hyper = float(np.mean(tu*(u-previous))/(rms*rms)
                      + te*(excess-previous_gain)/(SCALE_GAIN*SCALE_GAIN) - ds)
        merit = max(float(np.max(abs(f))), float(np.max(abs(gauge))), abs(hyper))
        history.append(merit)
        if merit < NEWTON_TOL:
            break
        # dF/de = (F+u)/(1+e), exact because mu(e) is affine in 1+e.
        gain_column = (f + u) / (1. + excess)

        def action(z):
            du = z[:-3].reshape(u.shape)
            de, lx, ly = z[-3:]
            top = a.derivative(du, slope).ravel() + gain_column.ravel()*de
            top += translations[:, 0]*lx + translations[:, 1]*ly
            plane = (np.mean(tu*du)/(rms*rms) + te*de/(SCALE_GAIN*SCALE_GAIN))
            return np.r_[top, translations.T @ du.ravel(), plane]

        op = LinearOperator((u.size+3, u.size+3), matvec=action, dtype=float)
        pre_field = odd.Solver(h).preconditioner(a.mu, slope)
        pre = LinearOperator((u.size+3, u.size+3),
                             matvec=lambda z: np.r_[-pre_field @ z[:-3], z[-3:]],
                             dtype=float)
        rhs = np.r_[-f.ravel(), -gauge, -hyper]
        step, code = gmres(op, rhs, M=pre, rtol=2.e-10, atol=1.e-13,
                           restart=80, maxiter=14)
        codes.append(int(code))
        if code or not np.all(np.isfinite(step)):
            break
        u += step[:-3].reshape(u.shape)
        excess += float(step[-3])
    return {"status": "converged" if history and history[-1] < NEWTON_TOL else "inconclusive_failure",
            "iterations": len(history), "residual_history": history,
            "gmres_codes": codes, "field": u, "excess": excess}


def defects(field, excess, predictor, previous, direction, previous_gain, ds):
    translations = odd._translations(predictor)
    # Freeze the metric at the last accepted field throughout each step.
    rms = max(float(np.sqrt(np.mean(previous*previous))), 1.e-12)
    tu, te = direction
    hyper = (np.mean(tu*(field-previous))/(rms*rms)
             + te*(excess-previous_gain)/(SCALE_GAIN*SCALE_GAIN) - ds)
    return {"gauge_defect": float(np.max(abs(translations.T @ (field-predictor).ravel()))),
            "hyperplane_defect": abs(float(hyper)), "hyperplane_signed": float(hyper)}


def run(endpoint, previous, out_path, save_path):
    if endpoint.shape != (N, N, M) or previous.shape != endpoint.shape:
        raise ValueError("expected two real (45,45,48) fields")
    if not np.isfinite(endpoint).all() or not np.isfinite(previous).all():
        raise ValueError("input fields must be finite")
    h = b.Hexagon("even", N, M)
    current, prior = endpoint.astype(float), previous.astype(float)
    current_gain, prior_gain = BASE_GAIN, PREVIOUS_GAIN
    direction = tangent(current, prior)
    steps = []
    with tempfile.TemporaryDirectory(prefix="bressloff-switched-refined-"):
        for index in range(1, MAX_STEPS+1):
            predictor = current + DS*direction[0]
            predictor_gain = current_gain + DS*direction[1]
            result = correct(h, predictor, predictor_gain, current, current_gain, direction, DS)
            field, gain = result["field"], float(result["excess"])
            row = {k: v for k, v in result.items() if k != "field"}
            row.update({"step": index, "requested_step": DS, "predictor_gain": predictor_gain,
                        "attained_gain": gain, "gain_delta": gain-current_gain,
                        "tangent_gain_component": direction[1],
                        "guard": guard(h, field), "residuals": residuals(h, field, gain),
                        "defects": defects(field, gain, predictor, current, direction, current_gain, DS),
                        "rms": float(np.sqrt(np.mean(field*field)))})
            steps.append(row)
            physical_ok = max(row["residuals"].values()) <= PHYSICAL_TOL
            defect_ok = max(row["defects"]["gauge_defect"], row["defects"]["hyperplane_defect"]) <= 1.e-10
            if row["status"] != "converged" or not row["guard"]["passed"] or not physical_ok or not defect_ok:
                break
            prior, prior_gain = current, current_gain
            current, current_gain = field, gain
            direction = tangent(current, prior, current_gain, prior_gain)
            if current_gain >= .106:
                break
        last = steps[-1]
        verified = last["status"] == "converged" and last["guard"]["passed"] and \
            max(last["residuals"].values()) <= PHYSICAL_TOL and \
            max(last["defects"]["gauge_defect"], last["defects"]["hyperplane_defect"]) <= 1.e-10
        saved = None
        if verified:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = save_path.with_suffix(".tmp.npy")
            np.save(temporary, current, allow_pickle=False)
            os.replace(temporary, save_path)
            saved = {"path": save_path.name, "gain": current_gain,
                     "shape": list(current.shape), "sha256": sha256(save_path)}
    report = {
        "format": "bressloff-switched-refined-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "implementation_status": "bounded independent 5N pseudo-arclength corrected continuation with 3N/5N/7N checks",
        "public_claim_level": "finite-grid diagnostic; no global continuity claim",
        "retained_grid": N, "orientations": M, "bias": .01,
        "inputs": {"endpoint_gain": BASE_GAIN, "previous_gain": PREVIOUS_GAIN,
                   "endpoint_shape": list(endpoint.shape)},
        "operator": "full 5N physical Jacobian and exact gain derivative (F+u)/(1+excess)",
        "scaling": {"field": "last accepted solution RMS held fixed throughout each step", "gain": SCALE_GAIN},
        "step_size": DS, "steps": steps, "saved_last_verified": saved,
        "limits": ["3N/5N/7N residuals are finite response-grid checks, not continuum evidence.",
                   "A failed guard, Newton solve, or residual check is unresolved; continuity is not inferred.",
                   "Gain increases can degrade 3N accuracy even when the 5N corrector converges."],
        "next_discriminating_step": "Inspect the attained-gain residual trend and independently repeat the next signed 5N step with a smaller ds before making any branch claim.",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-path", type=Path, required=True)
    args = parser.parse_args()
    marker = os.environ.get("BRESSLOFF_PAUSE_MARKER")
    if marker and Path(marker).exists():
        raise SystemExit("pause marker present; refusing to launch")
    run(np.load(args.endpoint, allow_pickle=False), np.load(args.previous, allow_pickle=False),
        args.out, args.save_path)


if __name__ == "__main__":
    main()
