"""Bounded paired tangent continuation beyond the Figure 38 1.16 match."""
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
import bressloff_switched_refined as switched

N, M = 45, 48
START_GAIN = 0.15094055768557818
START_PREVIOUS_GAIN = 0.149941318494878
TARGET_GAIN = 0.175
SCALE_GAIN = switched.SCALE_GAIN
MAX_STEPS = 6
PHYSICAL_TOL = 1.0e-10
DEFECT_TOL = 1.0e-10


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_status(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{key}={value}" for key, value in values.items()) + "\n", encoding="utf-8")


def finite_field(path, expected=(N, N, M)):
    value = np.load(path, allow_pickle=False)
    if value.shape != expected or value.dtype != np.float64 or not np.isfinite(value).all():
        raise ValueError(f"invalid finite field input: {path}")
    return value.astype(float, copy=False)


def match_guard(h, field, phase):
    result = matched.guard(h, field, phase)
    result["passed"] = bool(result["minimum_magnitude"] >= matched.MIN_BRANCH_MAGNITUDE and
                             abs(result["phase_error"]) <= 0.35)
    return result


def accepted(row):
    residuals = row["switched_residuals"]
    defects = row["switched_defects"]
    return (row["switched_status"] == "converged" and row["reverse_status"] == "converged"
            and row["switched_guard"]["passed"] and row["reverse_guard"]["passed"]
            and max(residuals["residual_5n"], residuals["residual_7n"]) <= PHYSICAL_TOL
            and max(defects["gauge_defect"], defects["hyperplane_defect"]) <= DEFECT_TOL
            and max(row["reverse_checks"][k] for k in
                    ("residual_5n_corrector", "residual_7n_independent")) < 1.5e-12)


def save_field(path, field):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp.npy")
    np.save(temporary, field, allow_pickle=False)
    os.replace(temporary, path)
    return {"path": path.name, "shape": list(field.shape), "sha256": sha256(path)}


def run(switched_45_path, switched_46_path, reverse_last_path, reverse_endpoint_path,
        out, status, expected_switched_hash, expected_reverse_hash):
    marker = os.environ.get("BRESSLOFF_PAUSE_MARKER")
    if marker and Path(marker).exists():
        raise SystemExit("pause marker present; refusing to launch")
    reports = Path(__file__).resolve().parents[1] / "reports"
    def prior(key):
        return json.loads((reports / f"bressloff-{key}.json").read_bytes())
    retained = prior("switched-forward")["retained"]
    if (sha256(switched_45_path) != retained["penultimate"]["sha256"]
            or sha256(switched_46_path) != expected_switched_hash
            or expected_switched_hash != retained["endpoint"]["sha256"]
            or sha256(reverse_last_path) != expected_reverse_hash
            or expected_reverse_hash != prior("matched-forward")["last_match"]["reverse_sha256"]
            or sha256(reverse_endpoint_path) != prior("matched-extension")["saved_endpoint"]["sha256"]):
        raise ValueError("1.16 restart hash does not match the supplied report values")
    h = switched.b.Hexagon("even", N, M)
    s_previous, s_current = finite_field(switched_45_path), finite_field(switched_46_path)
    r_current, r_previous_seed = finite_field(reverse_last_path), finite_field(reverse_endpoint_path)
    phase = switched.guard(h, s_current)["invariant_phase"]
    r_previous_gain = 0.10499142804688863
    s_previous_gain, s_current_gain = START_PREVIOUS_GAIN, START_GAIN
    r_previous = r_previous_seed
    direction = switched.tangent(s_current, s_previous, s_current_gain, s_previous_gain)
    rows, retained = [], []
    ds = 0.5
    write_status(status, phase="starting", solver_pid=os.getpid(), outputs=out.as_posix(),
                 start_gain=START_GAIN, target_gain=TARGET_GAIN)
    for index in range(1, MAX_STEPS + 1):
        if marker and Path(marker).exists():
            write_status(status, phase="paused", step=index - 1, solver_pid=os.getpid(), outputs=out.as_posix())
            break
        solved = None
        for trial_ds in (ds, ds / 2.0, ds / 4.0):
            predictor = s_current + trial_ds * direction[0]
            predictor_gain = s_current_gain + trial_ds * direction[1]
            candidate = switched.correct(h, predictor, predictor_gain, s_current, s_current_gain,
                                         direction, trial_ds)
            field, gain = candidate["field"], float(candidate["excess"])
            sr = switched.residuals(h, field, gain)
            sg = switched.guard(h, field)
            sd = switched.defects(field, gain, predictor, s_current, direction, s_current_gain, trial_ds)
            if candidate["status"] == "converged" and sg["passed"] and \
                    max(sr["residual_5n"], sr["residual_7n"]) <= PHYSICAL_TOL \
                    and max(sd["gauge_defect"], sd["hyperplane_defect"]) <= DEFECT_TOL:
                solved = (trial_ds, field, gain, candidate, sr, sg, sd)
                break
        if solved is None:
            rows.append({"step": index, "status": "unresolved", "reason": "switched corrector or guard failed"})
            write_status(status, phase="unresolved", step=index, solver_pid=os.getpid(), outputs=out.as_posix())
            break
        trial_ds, s_field, gain, candidate, sr, sg, sd = solved
        slope = (r_current - r_previous) / (s_current_gain - r_previous_gain)
        reverse_predictor = r_current + slope * (gain - s_current_gain)
        reverse = matched.fixed_gain_correct(h, reverse_predictor, gain)
        r_field = reverse["field"]
        rg = match_guard(h, r_field, matched.guard(h, r_current)["invariant_phase"])
        row = {"step": index, "requested_ds": trial_ds, "attained_gain": gain,
               "switched_status": candidate["status"], "switched_iterations": candidate["iterations"],
               "switched_residuals": sr, "switched_guard": sg, "switched_defects": sd,
               "switched_tangent_gain": direction[1], "switched_rms": float(np.sqrt(np.mean(s_field*s_field))),
               "reverse_status": reverse["status"], "reverse_checks": reverse["checks"],
               "reverse_guard": rg, "reverse_rms": float(np.sqrt(np.mean(r_field*r_field))),
               "phase_difference": float(np.angle(np.exp(1j * (sg["invariant_phase"] -
                                                                   switched.guard(h, r_field)["invariant_phase"]))))}
        if accepted(row):
            comparison = orbit.orbit_distance(r_field, s_field, grid=1024)
            row["orbit_distance_1024"] = comparison
            rows.append(row)
            retained.append({"gain": gain,
                             "switched": save_field(out / f"switched-step-{index:03d}.npy", s_field),
                             "reverse": save_field(out / f"reverse-45-gain-{index:03d}.npy", r_field)})
            s_previous, s_previous_gain = s_current, s_current_gain
            s_current, s_current_gain = s_field, gain
            direction = switched.tangent(s_current, s_previous, s_current_gain, s_previous_gain)
            r_previous, r_previous_gain = r_current, s_previous_gain
            r_current = r_field
            ds = trial_ds
            write_status(status, phase="accepted", step=index, solver_pid=os.getpid(), outputs=out.as_posix(),
                         gain=gain, orbit_lower=comparison["global_lower"], orbit_upper=comparison["global_upper"],
                         switched_tangent_gain=direction[1], switched_phase=sg["invariant_phase"],
                         reverse_phase=rg["invariant_phase"])
            if gain >= TARGET_GAIN - 1.e-12:
                break
        else:
            rows.append({"step": index, "status": "unresolved", "reason": "reverse corrector or guard failed",
                         "gain": gain, "switched": {"residuals": sr, "guard": sg},
                         "reverse": {"checks": reverse["checks"], "guard": rg}})
            write_status(status, phase="unresolved", step=index, solver_pid=os.getpid(), outputs=out.as_posix())
            break
    report = {"format": "bressloff-branch-tangents-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "source_url": "https://doi.org/10.1098/rstb.2000.0769",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
              "implementation_status": "bounded paired pseudo-arclength continuation with exact same-gain reverse matches",
              "public_claim_level": "finite-grid diagnostic; no global branch or junction claim",
              "retained_grid": N, "orientations": M, "bias": 0.01, "start_gain": START_GAIN,
              "target_gain": TARGET_GAIN, "max_steps": MAX_STEPS, "rows": rows, "retained": retained,
              "input_hashes": {"switched_step_45": sha256(switched_45_path), "switched_step_46": sha256(switched_46_path),
                               "reverse_last": sha256(reverse_last_path), "reverse_endpoint": sha256(reverse_endpoint_path)},
              "limits": ["5N is the corrector grid and 7N is an independent finite-grid check; 3N is informational.",
                         "Only rows passing both correctors, guards, residuals and arclength defects receive orbit comparisons.",
                         "The 1024-grid orbit bracket is a finite N45,M48 diagnostic, not a global connection result."],
              "next_discriminating_step": "If the bounded minimum persists, repeat the nearest candidate with ds=0.125 and independent restart hashes.",
              "reproducible_cli": "python tools/bressloff_branch_tangents.py --switched-45 Figure38-116/switched_forward/switched-forward-penultimate.npy --switched-46 Figure38-116/switched_forward/switched-forward-endpoint.npy --reverse-last Figure38-116/matched_forward/reverse-45-last.npy --reverse-endpoint Figure38-116/matched_extension/reverse-45-endpoint.npy --out Figure38-117/branch_tangents --status Figure38-117/branch_tangents/status.txt --expected-switched-hash 845f2c7c0e227561719443f35e2b0785724075ac2e9655cee4d94ee00ea4a1c8 --expected-reverse-hash cd21db1e06be6148c98e643bd4b67a5b1943dc3520e12557eecca21c9c37931e"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "bressloff-branch-tangents.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("switched-45", "switched-46", "reverse-last", "reverse-endpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--expected-switched-hash", required=True)
    parser.add_argument("--expected-reverse-hash", required=True)
    args = parser.parse_args()
    run(args.switched_45, args.switched_46, args.reverse_last, args.reverse_endpoint,
        args.out, args.status, args.expected_switched_hash, args.expected_reverse_hash)


if __name__ == "__main__":
    main()
