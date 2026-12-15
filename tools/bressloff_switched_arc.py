"""Bounded guarded continuation of the switched N45 state beyond 10 percent."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

import bressloff_odd_endpoint as endpoint
import bressloff_odd_compare as odd
from bressloff_beyond import interpolate
from bressloff_oversample import b

EXPECTED_PHASE = -1.578
MIN_MAGNITUDE = .05
PHASE_TOLERANCE = .35
RELAXED_TOLERANCE = 1.e-10


def guard(h, field):
    amps = odd.amplitudes(h, field)
    minimum = float(np.min(np.abs(amps)))
    phase = odd.invariant_phase(amps)
    phase_error = float(np.angle(np.exp(1j * (phase - EXPECTED_PHASE))))
    return {"minimum_magnitude": minimum, "invariant_phase": phase,
            "phase_error": phase_error,
            "passed": bool(minimum >= MIN_MAGNITUDE and abs(phase_error) <= PHASE_TOLERANCE)}


def physical(h, field, excess, reference):
    a3 = odd.Padded(h, 3 * h.n, excess)
    a5 = odd.Padded(h, 5 * h.n, excess)
    raw_t = odd.switch._translations(reference)
    t, _ = np.linalg.qr(raw_t)
    t = t[:, :2]
    return {
        "residual_3n": float(np.max(np.abs(a3.rhs(field)))),
        "residual_5n": float(np.max(np.abs(a5.rhs(field)))),
        "independent_residual_3n": float(np.max(np.abs(odd.independent_rhs(a3, field)))),
        "translation_gauge_residual": float(np.max(np.abs(t.T @ (field.ravel() - reference.ravel())))),
        "rms": float(np.sqrt(np.mean(field * field))),
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def actual_defects(h, field, excess, reference, tangent, previous, previous_gain, ds):
    raw_t = odd.switch._translations(reference)
    translations, _ = np.linalg.qr(raw_t)
    translations = translations[:, :2]
    rms = max(float(np.sqrt(np.mean(previous * previous))), 1.e-12)
    tu, te = tangent
    gauge = float(np.max(np.abs(translations.T @ (field.ravel() - reference.ravel()))))
    hyper = float(np.mean(tu * (field - previous)) / (rms * rms)
                  + te * (excess - previous_gain) / (.01 * .01) - ds)
    return {"gauge_defect": gauge, "hyperplane_defect": abs(hyper),
            "hyperplane_signed": hyper}


def bordered_arc_corrector(h, predictor, predictor_gain, previous, previous_gain,
                           tangent, ds, max_newton=10):
    """Solve F(u,e)=0 with two translation gauges and a secant hyperplane."""
    u = predictor.copy()
    excess = float(predictor_gain)
    raw_t = odd.switch._translations(predictor)
    translations, _ = np.linalg.qr(raw_t)
    translations = translations[:, :2]
    reference_rms = max(float(np.sqrt(np.mean(previous * previous))), 1.e-12)
    scale_e = .01
    history, codes = [], []
    tu, te = tangent
    for _ in range(max_newton):
        a = odd.Padded(h, 3 * h.n, excess)
        response, slope = odd.b.response(a.lift(u), h.bias)
        residual = a.rhs(u).ravel()
        gauge = translations.T @ (u.ravel() - predictor.ravel())
        hyper = float(np.mean(tu * (u - previous)) / (reference_rms * reference_rms)
                      + te * (excess - previous_gain) / (scale_e * scale_e) - ds)
        merit = max(float(np.max(np.abs(residual))), float(np.max(np.abs(gauge))), abs(hyper))
        history.append(merit)
        if merit < 2.e-13:
            break
        eps = 1.e-6
        gain_rhs = (odd.Padded(h, 3 * h.n, excess + eps).rhs(u) - a.rhs(u)) / eps
        def action(z):
            du = z[:-3].reshape(u.shape)
            top = a.derivative(du, slope).ravel() + gain_rhs.ravel() * z[-3]
            top += translations @ z[-2:]
            bottom = translations.T @ du.ravel()
            plane = (np.mean(tu * du) / (reference_rms * reference_rms)
                     + te * z[-3] / (scale_e * scale_e))
            return np.r_[top, bottom, plane]
        op = odd.LinearOperator((u.size + 3, u.size + 3), matvec=action, dtype=float)
        pre_field = odd.Solver(h).preconditioner(a.mu, slope)
        pre = odd.LinearOperator((u.size + 3, u.size + 3),
                                 matvec=lambda z: np.r_[-pre_field @ z[:-3], z[-3:]], dtype=float)
        rhs = np.r_[-residual, -gauge, -hyper]
        step, code = odd.gmres(op, rhs, M=pre, rtol=2.e-11, atol=2.e-14,
                               restart=60, maxiter=8)
        codes.append(int(code))
        if code or not np.all(np.isfinite(step)):
            break
        u += step[:-3].reshape(u.shape)
        excess += float(step[-3])
    result = {"status": "converged" if history and history[-1] < 2.e-13 else "inconclusive_failure",
              "iterations": len(history), "residual_history": history, "gmres_codes": codes,
              "field": u, "excess": excess,
              "gauge_reference": "predictor", "hyperplane": "secant_arclength",
              "normalized_field_rms": float(np.sqrt(np.mean((u-previous)**2)) / reference_rms),
              "gain_delta": float(excess-previous_gain)}
    return result


def replay_endpoint():
    h25, _base, _t, rows, _hit, states = endpoint.continue_n25()
    stored = {float(x): (field.copy(), float(gain)) for x, field, gain in states}
    if 28.0 not in stored:
        raise ArithmeticError("continue_n25 did not retain alpha-28 field")
    h45 = b.Hexagon("even", 45, 48)
    seed, gain = stored[28.0]
    transferred = interpolate(seed, h45.mode.shape)
    # Explicitly replay the 17 guarded .10 steps, retaining both adjacent fields.
    count = max(1, int(np.ceil((.10 - gain) / .001)))
    current = transferred
    history = []
    previous = None
    previous_gain = None
    last_gain = gain
    for excess in np.linspace(gain, .10, count + 1)[1:]:
        result = odd.fixed_gain_correct(h45, current, float(excess))
        candidate = result["field"]
        g = guard(h45, candidate)
        p = physical(h45, candidate, float(excess), current)
        row = {k: v for k, v in result.items() if k != "field"}
        row.update({"excess": float(excess), "guard": g, "physical": p})
        history.append(row)
        if not g["passed"] or not physical_ok(p):
            raise ArithmeticError(".10 replay failed branch or physical guard")
        previous, previous_gain = current.copy(), float(last_gain)
        current = candidate
        last_gain = float(excess)
    return h45, current, previous, previous_gain, history


def physical_ok(check):
    return all(np.isfinite(check[k]) and check[k] <= RELAXED_TOLERANCE
               for k in ("residual_3n", "residual_5n", "independent_residual_3n",
                         "translation_gauge_residual"))


def save_checked(path, field, h, excess, reference):
    g = guard(h, field)
    p = physical(h, field, excess, reference)
    if field.shape != h.mode.shape or not np.isrealobj(field) or not g["passed"]:
        raise ArithmeticError(f"refusing unguarded save {path}")
    if max(p["residual_3n"], p["residual_5n"], p["independent_residual_3n"]) > RELAXED_TOLERANCE:
        raise ArithmeticError(f"refusing nonphysical save {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem + ".", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.save(temporary, field, allow_pickle=False)
        saved = Path(str(temporary) + ".npy")
        os.replace(saved, path)
    finally:
        temporary.unlink(missing_ok=True)
        Path(str(temporary) + ".npy").unlink(missing_ok=True)
    return {"guard": g, "physical": p, "path": str(path.name), "shape": list(field.shape)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-folder", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="use already saved .10 and predecessor fields; do not replay")
    args = parser.parse_args()
    marker = os.environ.get("BRESSLOFF_PAUSE_MARKER")
    if marker and Path(marker).exists():
        raise SystemExit("pause marker present; refusing to launch")
    with tempfile.TemporaryDirectory(prefix="bressloff-switched-arc-"):
        h = b.Hexagon("even", 45, 48)
        if args.resume:
            baseline = Path(__file__).resolve().parents[1]/"reports/bressloff-odd-compare.json"
            rows = json.loads(baseline.read_bytes())["rows"]
            history = next(row["gain_history"] for row in rows
                           if row["attained_excess"] == .10 and row["seed_alpha_n25"] == 28)
            predecessor_gain = float(history[-2]["requested_excess"])
            endpoint_field = np.load(args.save_folder / "switched-45-10.npy", allow_pickle=False)
            predecessor = np.load(args.save_folder / "switched-45-prev.npy", allow_pickle=False)
            for field in (endpoint_field, predecessor):
                if field.shape != h.mode.shape or field.dtype != np.float64 or not np.isfinite(field).all():
                    raise ValueError("invalid saved N45 field")
            saved_endpoint = {"path": "switched-45-10.npy", "reused": True,
                              "gain": .10, "guard": guard(h, endpoint_field),
                              "physical": physical(h, endpoint_field, .10, predecessor)}
            saved_previous = {"path": "switched-45-prev.npy", "reused": True,
                              "gain": predecessor_gain, "guard": guard(h, predecessor),
                              "physical": physical(h, predecessor, predecessor_gain, predecessor)}
            for saved, step in zip((saved_previous, saved_endpoint), history[-2:]):
                check = saved["guard"]
                if not check["passed"] or not physical_ok(saved["physical"]) or abs(
                        check["minimum_magnitude"] - step["branch_min_magnitude"]) > 1e-8:
                    raise ValueError("saved field failed branch or residual check")
        else:
            h, endpoint_field, predecessor, predecessor_gain, history = replay_endpoint()
            saved_endpoint = save_checked(args.save_folder / "switched-45-10.npy", endpoint_field, h, .10, endpoint_field)
            saved_previous = save_checked(args.save_folder / "switched-45-prev.npy", predecessor, h,
                                          predecessor_gain, predecessor)
        du = endpoint_field - predecessor
        de = .10 - predecessor_gain
        reference_rms = max(float(np.sqrt(np.mean(endpoint_field * endpoint_field))), 1.e-12)
        tangent_norm = np.sqrt(np.mean(du * du) / reference_rms**2 + (de/.01)**2)
        tangent = (du / tangent_norm, de / tangent_norm)
        ds = .08
        predictor = endpoint_field + ds * tangent[0]
        predictor_gain = .10 + ds * tangent[1]
        result = bordered_arc_corrector(h, predictor, predictor_gain, endpoint_field, .10,
                                        tangent, ds)
        arc_field = result["field"]
        arc_guard = guard(h, arc_field)
        actual_excess = float(result["excess"])
        arc_physical = physical(h, arc_field, actual_excess, predictor)
        defects = actual_defects(h, arc_field, actual_excess, predictor, tangent,
                                 endpoint_field, .10, ds)
        arc_status = result["status"] if arc_guard["passed"] else "branch_identity_failure"
        if not physical_ok(arc_physical) or max(defects["gauge_defect"], defects["hyperplane_defect"]) > 1.e-10:
            arc_status = "inconclusive_failure"
        arc = {k: v for k, v in result.items() if k != "field"}
        arc.update({"excess": actual_excess, "requested_predictor_gain": predictor_gain,
                    "gain_change": actual_excess-.10, "status": arc_status,
                    "guard": arc_guard, "physical": arc_physical, "defects": defects,
                    "predictor_kind": "bordered_secant_hyperplane"})
        endpoint_path = args.save_folder / "switched-45-10.npy"
        predecessor_path = args.save_folder / "switched-45-prev.npy"
        report = {
            "format": "bressloff-switched-arc-v1", "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "source_url": "https://doi.org/10.1098/rstb.2000.0769",
            "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
            "implementation_status": "bounded switched N45 bordered pseudo-arclength continuation",
            "public_claim_level": "single guarded finite-grid continuation step; no global branch claim",
            "retained_grid": 45, "orientations": 48, "bias": .01,
            "endpoint": {**saved_endpoint, "sha256": sha256(endpoint_path)},
            "predecessor": {**saved_previous, "sha256": sha256(predecessor_path),
                            "gain": predecessor_gain},
            "history_source": "odd-compare" if args.resume else "fresh replay",
            "replay_steps": history, "arc_steps": [arc], "arc_step_size": ds,
            "baseline_source_report": "reports/bressloff-odd-compare.json",
            "limits": ["Only one post-.10 tangent step was attempted.",
                       "3N/5N checks are finite-grid residuals, not continuum evidence.",
                       "A guard or solver failure is unresolved and does not exclude continuation."],
            "next_discriminating_step": "Repeat signed steps with a 5N corrector and compare 3N and 7N residuals.",
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
