"""Continue the verified reverse-45 endpoint to the switched branch gain."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

import bressloff_matched_extension as matched
import bressloff_orbit_distance as orbit

N, M = 45, 48
START_GAIN = 0.10499142804688863
TARGET_GAIN = 0.13095806265538582
MAX_STEP = 0.005
LAST_GAIN = 0.15094055768557818
PHASE_TOL = 0.35
MIN_MAGNITUDE = 1.e-4


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strict_guard(h, field, reference_phase):
    result = matched.guard(h, field, reference_phase)
    result["minimum_allowed_magnitude"] = MIN_MAGNITUDE
    result["phase_tolerance"] = PHASE_TOL
    result["passed"] = bool(result["minimum_magnitude"] >= MIN_MAGNITUDE and
                             abs(result["phase_error"]) <= PHASE_TOL)
    return result


def run(reverse_endpoint, reverse_seed, forward_reference, output, save_path, last_reference):
    reverse_endpoint_path = Path(reverse_endpoint)
    reverse_seed_path = Path(reverse_seed)
    forward_reference_path = Path(forward_reference)
    save_path = Path(save_path)
    h = matched.b.Hexagon("even", N, M)
    reverse_endpoint = np.load(reverse_endpoint_path, allow_pickle=False)
    reverse_seed = np.load(reverse_seed_path, allow_pickle=False)
    forward = np.load(forward_reference_path, allow_pickle=False)
    expected_shape = (N, N, M)
    if any(x.shape != expected_shape for x in (reverse_endpoint, reverse_seed, forward)):
        raise ValueError("all fields must have shape (45,45,48)")
    if not all(np.isfinite(x).all() for x in (reverse_endpoint, reverse_seed, forward)):
        raise ValueError("input fields must be finite")
    src = json.loads((matched.b.ROOT/"reports/bressloff-matched-extension.json").read_bytes())
    if (sha256(reverse_endpoint_path) != src["saved_endpoint"]["sha256"]
            or START_GAIN != src["saved_endpoint"]["gain"]):
        raise ValueError("unverified starting endpoint")
    reverse_phase = float(np.angle(np.prod(matched.amplitudes(h, reverse_endpoint))))
    current, current_gain = reverse_endpoint, START_GAIN
    previous, previous_gain = reverse_seed, 0.1
    steps = []
    while current_gain < TARGET_GAIN - 1.e-15:
        next_gain = min(TARGET_GAIN, current_gain + MAX_STEP)
        slope = (current - previous) / (current_gain - previous_gain)
        predictor = current + slope * (next_gain - current_gain)
        result = matched.fixed_gain_correct(h, predictor, next_gain)
        field = result["field"]
        row = {k: v for k, v in result.items() if k != "field"}
        row.update({"requested_gain": next_gain, "attained_gain": next_gain,
                    "predictor": "secant" if len(steps) or previous_gain < current_gain else "endpoint",
                    "guard": strict_guard(h, field, reverse_phase),
                    "rms": float(np.sqrt(np.mean(field * field)))})
        steps.append(row)
        if row["status"] != "converged" or not row["guard"]["passed"]:
            break
        previous, previous_gain = current, current_gain
        current, current_gain = field, next_gain
    verified = bool(steps and current_gain == TARGET_GAIN and
                    steps[-1]["status"] == "converged" and steps[-1]["guard"]["passed"] and
                    all(s["checks"]["residual_5n_corrector"] < 1.5e-12 and
                        s["checks"]["residual_7n_independent"] < 1.5e-12 for s in steps))
    saved = None
    if verified:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        temp = save_path.with_suffix(".tmp.npy")
        if save_path.exists():
            if not np.array_equal(np.load(save_path, allow_pickle=False), current):
                raise FileExistsError("endpoint exists and does not match solved field")
        else:
            np.save(temp, current, allow_pickle=False)
            os.replace(temp, save_path)
        saved = {"path": save_path.name, "gain": current_gain,
                 "shape": list(current.shape), "sha256": sha256(save_path)}
    forward_checks = matched.residuals(h, forward, TARGET_GAIN)
    forward_guard = matched.guard(h, forward, -1.578)
    if (not verified or not forward_guard["passed"] or
            max(forward_checks[k] for k in ("residual_5n_corrector", "residual_7n_independent")) >= 1e-10):
        raise ValueError("unverified first match")
    comparison = orbit.orbit_distance(current, forward, grid=1024)
    last = np.load(last_reference, allow_pickle=False)
    checks = matched.residuals(h, last, LAST_GAIN)
    if (not matched.guard(h, last, -1.578)["passed"] or
            max(checks[k] for k in ("residual_5n_corrector", "residual_7n_independent")) >= 1e-10):
        raise ValueError("unverified final switched field")
    extra = []
    while current_gain < LAST_GAIN - 1e-15:
        gain = min(current_gain + MAX_STEP, LAST_GAIN)
        prediction = current + (gain-current_gain)*(current-previous)/(current_gain-previous_gain)
        solve = matched.fixed_gain_correct(h, prediction, gain)
        field = solve.pop("field")
        guard = strict_guard(h, field, reverse_phase)
        if solve["status"] != "converged" or not guard["passed"]:
            raise ValueError(f"unresolved final match at {gain}")
        extra.append(dict(gain=gain, guard=guard, **solve))
        previous, previous_gain = current, current_gain
        current, current_gain = field, gain
    last_path = save_path.with_name("reverse-45-last.npy")
    np.save(last_path, current, allow_pickle=False)
    final = dict(gain=current_gain, steps=extra, forward_checks=checks,
                 forward_sha256=sha256(last_reference), reverse_sha256=sha256(last_path),
                 orbit_distance_1024=orbit.orbit_distance(current, last, grid=1024))
    report = {
        "format": "bressloff-matched-forward-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "implementation_status": "bounded reverse-45 continuation to exact switched branch gain with reused 5N corrector and 7N checks",
        "public_claim_level": "finite-grid same-gain orbit diagnostic; no global branch claim",
        "retained_grid": N, "orientations": M, "bias": 0.01,
        "units_and_quadratures": "dimensionless excess gain; real physical field; Fourier coefficients use h.waves.conj() @ u.ravel() / u.size",
        "inputs": {"start_gain": START_GAIN, "target_gain": TARGET_GAIN,
                   "reverse_endpoint_sha256": sha256(reverse_endpoint_path),
                   "reverse_seed_sha256": sha256(reverse_seed_path),
                   "forward_reference_sha256": sha256(forward_reference_path),
                   "forward_reference": "switched-forward-step-026.npy"},
        "step_size_max": MAX_STEP, "steps": steps,
        "verified_endpoint": verified, "saved_endpoint": saved,
        "forward_reference_checks": forward_checks,
        "forward_reference_guard": forward_guard,
        "orbit_distance_1024": comparison, "last_match": final,
        "limits": ["5N is the corrector grid; 7N is an independent finite-grid check; 3N is informational.",
                   "The 1024-grid global lower/upper values are finite N45,M48 torus-orbit brackets over 12 symmetries.",
                   "No continuum, global connection, or global separation claim follows."],
        "reproducible_cli": "python tools/bressloff_matched_forward.py --reverse-endpoint Figure38-116/matched_extension/reverse-45-endpoint.npy --reverse-seed Figure38-connection/reverse-45-0.npy --forward-reference Figure38-116/switched_forward/switched-forward-step-026.npy --last-reference Figure38-116/switched_forward/switched-forward-endpoint.npy --out replay/bressloff-matched-forward.json --save-path replay/matched_forward/reverse-45-endpoint.npy",
        "next_discriminating_step": "Repeat the same-gain 1024-grid orbit bracket after independently continuing both states with smaller gain steps near any phase or distance turn."
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse-endpoint", type=Path, required=True)
    p.add_argument("--reverse-seed", type=Path, required=True)
    p.add_argument("--forward-reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-path", type=Path, required=True)
    p.add_argument("--last-reference", type=Path, required=True)
    args = p.parse_args()
    marker = os.environ.get("BRESSLOFF_PAUSE_MARKER")
    if marker and Path(marker).exists():
        raise SystemExit("pause marker present; refusing to launch")
    run(args.reverse_endpoint, args.reverse_seed, args.forward_reference, args.out, args.save_path, args.last_reference)


if __name__ == "__main__":
    main()
