"""Continue the verified switched N45 branch beyond the 10.49914% state."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

import bressloff_switched_refined as refined

TARGET_GAIN = 0.15
STEP_SIZE = 0.10
MAX_STEPS = 60
PHYSICAL_TOL = 1.0e-10
DEFECT_TOL = 1.0e-10


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_status(path, **values):
    lines = [f"{key}={value}" for key, value in values.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def replay_secant(h, saved_endpoint_path, saved_endpoint, previous, out, status):
    """Replay the validated 5N sequence and return step 4 -> saved step 5."""
    base_path = saved_endpoint_path.parent / "switched-45-10.npy"
    if not base_path.exists():
        raise FileNotFoundError(f"missing saved 10% base: {base_path}")
    base = np.load(base_path, allow_pickle=False)
    current, prior = previous.copy(), base.copy()
    current_gain, prior_gain = refined.PREVIOUS_GAIN, refined.BASE_GAIN
    direction = refined.tangent(prior, current, prior_gain, current_gain)
    replay = []
    for step in range(1, 6):
        predictor = prior + refined.DS * direction[0]
        predictor_gain = prior_gain + refined.DS * direction[1]
        result = refined.correct(h, predictor, predictor_gain, prior, prior_gain,
                                 direction, refined.DS)
        field, gain = result["field"], float(result["excess"])
        row = {key: value for key, value in result.items() if key != "field"}
        row.update({"step": step, "attained_gain": gain,
                    "residuals": refined.residuals(h, field, gain),
                    "guard": refined.guard(h, field),
                    "defects": refined.defects(field, gain, predictor, prior,
                                                direction, prior_gain, refined.DS)})
        replay.append(row)
        if (row["status"] != "converged" or not row["guard"]["passed"] or
                max(row["residuals"].values()) > PHYSICAL_TOL or
                max(row["defects"]["gauge_defect"], row["defects"]["hyperplane_defect"]) > DEFECT_TOL):
            raise RuntimeError(f"replay step {step} failed; continuation unresolved")
        if step == 4:
            prior4, gain4 = field.copy(), gain
        # Reproduce the original predictor. The second secant spans two
        # intervals, from the pre-10% field to the first replay solution.
        if step > 1:
            current, current_gain = prior, prior_gain
        prior, prior_gain = field, gain
        direction = refined.tangent(prior, current, prior_gain, current_gain)
        write_status(status, phase="replay", step=step, gain=gain,
                     solver_pid=os.getpid(), outputs=str(out))
    saved_norm = float(np.sqrt(np.mean((prior - saved_endpoint) ** 2)))
    if not saved_norm <= 1.e-8:
        raise RuntimeError(f"replayed step-5 field mismatch: RMS {saved_norm}")
    return prior4, gain4, prior, prior_gain, direction, replay, saved_norm


def save_field(path, field):
    temporary = path.with_suffix(path.suffix + ".tmp.npy")
    np.save(temporary, field, allow_pickle=False)
    os.replace(temporary, path)
    return {"path": path.name, "shape": list(field.shape), "sha256": sha256(path)}


def response_passes(checks):
    """Require the independent 5N and 7N checks; 3N is informational."""
    return (np.isfinite(checks["residual_3n"]) and
            np.isfinite(checks["residual_5n"]) and checks["residual_5n"] <= PHYSICAL_TOL and
            np.isfinite(checks["residual_7n"]) and checks["residual_7n"] <= PHYSICAL_TOL)


def run(endpoint_path, previous_path, out, status):
    marker = os.environ.get("BRESSLOFF_PAUSE_MARKER")
    if marker and Path(marker).exists():
        raise SystemExit("pause marker present; refusing to launch")
    h = refined.b.Hexagon("even", refined.N, refined.M)
    endpoint = np.load(endpoint_path, allow_pickle=False)
    previous = np.load(previous_path, allow_pickle=False)
    if endpoint.shape != (45, 45, 48) or previous.shape != endpoint.shape:
        raise ValueError("expected two real (45,45,48) fields")
    if not np.isfinite(endpoint).all() or not np.isfinite(previous).all():
        raise ValueError("input fields must be finite")
    prev4, gain4, replay_endpoint, replay_gain, direction, replay, replay_error = replay_secant(
        h, endpoint_path, endpoint, previous, out, status)
    if abs(replay_gain - 0.10499142804688863) > 2e-10:
        raise RuntimeError(f"replayed endpoint gain mismatch: {replay_gain}")
    current, gain = endpoint.copy(), 0.10499142804688863
    direction = refined.tangent(current, prev4, gain, gain4)
    save_field(out / "switched-forward-penultimate.npy", prev4)
    save_field(out / "switched-forward-endpoint.npy", current)
    steps = []
    write_status(status, phase="forward", step=0, gain=gain,
                 solver_pid=os.getpid(), outputs=str(out))
    for index in range(1, MAX_STEPS + 1):
        predictor = current + STEP_SIZE * direction[0]
        predictor_gain = gain + STEP_SIZE * direction[1]
        result = refined.correct(h, predictor, predictor_gain, current, gain,
                                 direction, STEP_SIZE)
        field, attained = result["field"], float(result["excess"])
        row = {key: value for key, value in result.items() if key != "field"}
        row.update({"step": index, "requested_step": STEP_SIZE,
                    "predictor_gain": predictor_gain, "attained_gain": attained,
                    "gain_delta": attained - gain,
                    "tangent_gain_component": direction[1],
                    "guard": refined.guard(h, field),
                    "residuals": refined.residuals(h, field, attained),
                    "defects": refined.defects(field, attained, predictor, current,
                                                direction, gain, STEP_SIZE),
                    "rms": float(np.sqrt(np.mean(field * field)))})
        steps.append(row)
        save_field(out / f"switched-forward-step-{index:03d}.npy", field)
        write_status(status, phase="forward", step=index, gain=attained,
                     status=row["status"], residual_5n=row["residuals"]["residual_5n"],
                     residual_7n=row["residuals"]["residual_7n"],
                     branch_phase=row["guard"]["invariant_phase"],
                     tangent_gain=row["tangent_gain_component"],
                     solver_pid=os.getpid(), outputs=str(out))
        physical_ok = response_passes(row["residuals"])
        defect_ok = max(row["defects"]["gauge_defect"], row["defects"]["hyperplane_defect"]) <= DEFECT_TOL
        if row["status"] != "converged" or not row["guard"]["passed"] or not physical_ok or not defect_ok:
            row["unresolved"] = True
            break
        direction = refined.tangent(field, current, attained, gain)
        prev4, gain4 = current, gain
        current, gain = field, attained
        if gain >= TARGET_GAIN:
            break
    report = {
        "format": "bressloff-switched-forward-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "implementation_status": "bounded independent 5N pseudo-arclength continuation with 3N/7N checks",
        "public_claim_level": "finite-grid diagnostic; no global branch or junction claim",
        "retained_grid": 45, "orientations": 48, "bias": 0.01,
        "start_gain": 0.10499142804688863, "target_gain": TARGET_GAIN,
        "operator": "full 5N physical Jacobian and exact gain derivative (F+u)/(1+excess)",
        "scaling": {"field": "last accepted solution RMS held fixed throughout each step", "gain": 0.01},
        "step_size": STEP_SIZE, "replay_steps": replay, "steps": steps,
        "replay_endpoint_rms_difference": replay_error,
        "replay_policy": "Second predictor spans two intervals. Restart from the archived field at its exact gain.",
        "start_sha256": sha256(endpoint_path),
        "retained": {"penultimate": save_field(out / "switched-forward-penultimate.npy", prev4),
                     "endpoint": save_field(out / "switched-forward-endpoint.npy", current)},
        "limits": ["3N/5N/7N residuals are finite response-grid checks, not continuum evidence.",
                   "A failed guard, Newton solve, or residual check is unresolved; continuity is not inferred.",
                   "No junction comparison or local-spectrum conclusion is made in this report."],
        "next_discriminating_step": "Repeat the attained endpoint with an independent 7N corrector and compare any equal-gain candidate after translation alignment.",
        "reproducible_cli": "python tools/bressloff_switched_forward.py --endpoint Figure38-115/switched-45-refined.npy --previous Figure38-115/switched-45-prev.npy --out replay/switched_forward --status replay/switched_forward/status.txt --resume"
    }
    (out / "bressloff-switched-forward.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="explicit continuation mode")
    args = parser.parse_args()
    if not args.resume:
        parser.error("--resume is required for this continuation")
    args.out.mkdir(parents=True, exist_ok=True)
    write_status(args.status, phase="starting", solver_pid=os.getpid(), outputs=str(args.out))
    run(args.endpoint, args.previous, args.out, args.status)


if __name__ == "__main__":
    main()
