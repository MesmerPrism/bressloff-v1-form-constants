"""D6/translation-aligned fixed-gain midpoint diagnostic for Figure 38."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.optimize import minimize
from scipy.fft import fft2, ifft2, fftshift, ifftshift


GAIN = 0.01032
N, M = 45, 72
REFERENCE_GAP = 0.42816650046


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"seed hash mismatch: {path}")
    return True


def bracket_contains(value, bounds, tolerance=1e-12):
    return bool(float(bounds["lower"]) - tolerance <= float(value) <=
                float(bounds["upper"]) + tolerance)


def seed_mix(positive, aligned_switched, switched_fraction):
    fraction = float(switched_fraction)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("switched fraction must lie in [0, 1]")
    return (1.0 - fraction) * positive + fraction * aligned_switched


def pause(paths):
    found = [str(path) for path in paths if path is not None and Path(path).exists()]
    if found:
        raise RuntimeError("pause marker present: " + ", ".join(found))


def load_field(path):
    value = np.load(path, allow_pickle=False)
    if value.shape != (N, N, M) or value.dtype != np.float64 or not np.isfinite(value).all():
        raise ValueError(f"invalid generated N45/M72 field: {path}")
    return value


def shift(field, amount):
    n = field.shape[0]
    k = np.fft.fftfreq(n) * n
    phase = np.exp(1j * (k[:, None] * amount[0] + k[None, :] * amount[1]))
    return ifft2(fft2(field, axes=(0, 1), norm="forward") * phase[:, :, None],
                 axes=(0, 1), norm="forward").real


def d6_field(field, action, orbit_distance):
    coeff = fftshift(fft2(field, axes=(0, 1), norm="forward"), axes=(0, 1))
    matrix = np.asarray(action["matrix"], dtype=int)
    q = N // 2
    frequencies = np.arange(-q, q + 1)
    out = np.zeros_like(coeff)
    dropped = 0.0
    for i in frequencies:
        for j in frequencies:
            target = np.array([i, j]) @ matrix.T
            source = coeff[i + q, j + q, action["axes"]]
            if np.all(np.abs(target) <= q):
                out[target[0] + q, target[1] + q] = source
            else:
                dropped = max(dropped, float(np.max(np.abs(source))))
    result = ifft2(ifftshift(out, axes=(0, 1)), axes=(0, 1), norm="forward").real
    return result, dropped


def direct_translation(reference, candidate, h, odd_compare):
    """Minimize direct RMS distance with only continuum Fourier translation."""
    reference_amplitudes = odd_compare.amplitudes(h, reference)
    candidate_amplitudes = odd_compare.amplitudes(h, candidate)
    waves = odd_compare.switch._reciprocal_wave_vectors(h)
    initial = np.linalg.lstsq(waves[:2], np.angle(reference_amplitudes[:2] /
                                                   candidate_amplitudes[:2]), rcond=None)[0]
    objective = lambda amount: float(np.mean((reference - shift(candidate, amount)) ** 2))
    result = minimize(objective, initial, method="Nelder-Mead",
                      options={"maxiter": 220, "xatol": 1e-11, "fatol": 1e-24})
    value = min(float(result.fun), objective(initial))
    amount = result.x if result.fun <= objective(initial) else initial
    return {"translation": [float(x) for x in amount],
            "denominator_values": [[float(z.real), float(z.imag)] for z in candidate_amplitudes[:2]],
            "relative_distance": float(np.sqrt(value) /
                                       np.sqrt(np.mean(reference * reference))),
            "optimizer_success": bool(result.success), "optimizer_message": str(result.message)}


def align(reference, switched, actions, orbit_distance, h, odd_compare):
    rows = []
    for action in actions:
        transformed, dropped = d6_field(switched, action, orbit_distance)
        if dropped > 2e-13:
            rows.append({"handed": action["handed"], "turn": action["turn"],
                         "bandwidth_preserved": False, "dropped_max": dropped})
            continue
        aligned_translation = direct_translation(reference, transformed, h, odd_compare)
        aligned = shift(transformed, aligned_translation["translation"])
        rows.append({"handed": action["handed"], "turn": action["turn"],
                     "bandwidth_preserved": True, "dropped_max": dropped,
                     "translation": aligned_translation["translation"],
                     "denominator_values": aligned_translation["denominator_values"],
                     "relative_gap": aligned_translation["relative_distance"],
                     "optimizer_success": aligned_translation["optimizer_success"],
                     "optimizer_message": aligned_translation["optimizer_message"], "field": aligned})
    valid = [row for row in rows if row.get("bandwidth_preserved")]
    if not valid:
        raise ArithmeticError("all D6 actions lost retained bandwidth")
    best = min(valid, key=lambda row: row["relative_gap"])
    return best, rows


def metrics(h, field, gain, padded):
    amplitudes = h.waves.conj() @ field.ravel() / field.size
    triad = h.waves.real @ field.ravel() / field.size
    result = {"signed_triad_amplitude": [float(x) for x in triad],
              "amplitude_magnitudes": [float(abs(x)) for x in amplitudes],
              "invariant_phase": float(np.angle(np.prod(amplitudes))),
              "rms": float(np.sqrt(np.mean(field * field)))}
    for factor in (3, 5, 7):
        a = padded(h, factor * h.n, gain)
        result[f"residual_{factor}n"] = float(np.max(np.abs(a.rhs(field))))
    return result


def reference_row(report):
    grid = report["grid"]
    if grid["spatial"] != N or grid["orientations"] != M:
        raise ValueError("branch-zero grid mismatch")
    rows = [r for r in report["continuation_rows"] if r["gain"] == GAIN]
    if len(rows) != 1:
        raise ValueError("expected one branch-zero control at the selected gain")
    return rows[0]


def check_translation(reference, aligned):
    """Polish the measured alignment on a copy, keeping the Newton seeds fixed."""
    n = reference.shape[0]
    f, g = (np.fft.fft2(u, axes=(0, 1), norm="ortho") for u in (reference, aligned))
    k = np.rint(n * np.fft.fftfreq(n))
    modes = np.stack(np.meshgrid(k, k, indexing="ij"), axis=-1).reshape(-1, 2)
    power = np.vdot(f, f).real
    overlap = np.sum(f.conj() * g, axis=2).ravel() / power
    offset = np.zeros(2)
    for i in range(3):
        phase = np.exp(1j * (modes @ offset))
        correlation = overlap * phase
        gradient = 2 * correlation.imag @ modes
        hessian = 2 * (modes.T * correlation.real) @ modes
        curvature = np.linalg.eigvalsh(hessian)
        if min(curvature) <= 0:
            raise ArithmeticError("alignment lacks positive translation curvature")
        if i < 2:
            offset -= np.linalg.solve(hessian, gradient)
    gap = np.linalg.norm(f - g * phase.reshape(n, n, 1)) / np.sqrt(power)
    return {"refined_relative_gap": float(gap), "translation_correction": offset.tolist(),
            "hessian_eigenvalues": curvature.tolist(), "final_gradient_norm": float(np.linalg.norm(gradient))}


def run(args):
    pause(args.pause)
    repo = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo / "tools"))
    import bressloff_branch_angular as angular
    import bressloff_odd_compare as odd_compare
    import bressloff_orbit_bounds as bounds
    import bressloff_orbit_distance as orbit_distance
    from bressloff_oversample import Padded

    report = json.loads(Path(args.validated_report).read_text(encoding="utf-8"))
    row = next(item for item in report["rows"] if float(item["gain"]) == GAIN and
               int(item["n"]) == N and int(item["m"]) == M)
    fields = {}
    descriptors = {}
    for side in ("positive", "switched"):
        info = row["fields"][side]
        path = Path(args.input_dir) / info["path"]
        verify_digest(path, info["sha256"])
        fields[side] = load_field(path)
        descriptors[side] = {"path": info["path"], "sha256": digest(path), "shape": list(fields[side].shape)}
    pause(args.pause)
    h = angular.angular_hexagon(N, M)
    actions = list(orbit_distance.symmetries(M))
    aligned, action_rows = align(fields["positive"], fields["switched"], actions, orbit_distance, h, odd_compare)
    aligned_field = aligned.pop("field")
    action_diagnostics = [{key: value for key, value in item.items() if key != "field"}
                          for item in action_rows]
    aligned_checks = metrics(h, aligned_field, GAIN, Padded)
    if max(aligned_checks["residual_5n"], aligned_checks["residual_7n"]) > 2e-12:
        raise ArithmeticError("aligned endpoint failed 5N/7N stationarity")
    endpoint_gap = bounds.distances(fields["positive"], aligned_field, grid=128, depth=13)
    branch_zero = json.loads(args.branch_zero_report.read_text(encoding="utf-8"))
    branch_zero_row = reference_row(branch_zero)
    tracked_distance = branch_zero_row["orbit_gap"]
    bracket_tolerance = 1e-12
    orbit_bracket_guard = (bracket_contains(endpoint_gap["lower"], tracked_distance, bracket_tolerance) and
                           bracket_contains(endpoint_gap["upper"], tracked_distance, bracket_tolerance))
    direct_endpoint_gap = float(aligned["relative_gap"])
    direct_bracket_guard = bracket_contains(direct_endpoint_gap, tracked_distance, bracket_tolerance)
    independent = check_translation(fields["positive"], aligned_field)
    if (independent["final_gradient_norm"] > 1e-12 or not
            bracket_contains(independent["refined_relative_gap"], tracked_distance, bracket_tolerance)):
        raise ArithmeticError("Fourier translation check failed")
    if not orbit_bracket_guard or not direct_bracket_guard:
        raise ArithmeticError("aligned endpoint gap fell outside tracked branch-zero bounds")
    pause(args.pause)
    def trial(name, seed):
        pause(args.pause)
        result = odd_compare.fixed_gain_correct(h, seed, GAIN, max_newton=args.max_newton)
        checks = metrics(h, result["field"], GAIN, Padded)
        record = {k: v for k, v in result.items() if k != "field"}
        record.update({"checks": checks, "original_5n_residual": checks["residual_5n"],
                       "original_7n_residual": checks["residual_7n"],
                       "translation_gauge": result["translation_gauge_residual"]})
        tight = (checks["residual_5n"] < 2e-12 and checks["residual_7n"] < 2e-12 and
                 result["translation_gauge_residual"] < 2e-11)
        record["tight_stationary_and_gauged"] = bool(tight)
        if result["status"] in ("converged", "converged_relaxed") and tight:
            record["direct_to_positive"] = direct_translation(fields["positive"], result["field"], h, odd_compare)
            record["direct_to_switched_original"] = direct_translation(fields["switched"], result["field"], h, odd_compare)
            record["orbit_to_positive"] = bounds.distances(fields["positive"], result["field"], grid=128, depth=13)
            record["orbit_to_switched_original"] = bounds.distances(fields["switched"], result["field"], grid=128, depth=13)
            record["classification"] = "converged_field_quotiented_to_both_endpoints"
        else:
            record["classification"] = "failed_newton_diagnostic_only"
        record["trial"] = name
        pause(args.pause)
        return record

    trials = {
        "aligned_midpoint": trial("aligned_midpoint", seed_mix(fields["positive"], aligned_field, 0.5)),
        "fraction_switched_025": trial("fraction_switched_025", seed_mix(fields["positive"], aligned_field, 0.25)),
        "fraction_switched_075": trial("fraction_switched_075", seed_mix(fields["positive"], aligned_field, 0.75)),
        "unaligned_midpoint_control": trial("unaligned_midpoint_control", seed_mix(fields["positive"], fields["switched"], 0.5)),
    }
    trial_fractions = {"aligned_midpoint": 0.5, "fraction_switched_025": 0.25,
                       "fraction_switched_075": 0.75, "unaligned_midpoint_control": 0.5}
    for key, fraction in trial_fractions.items():
        trials[key]["switched_fraction"] = fraction
    alignment_record = {k: v for k, v in aligned.items()}
    alignment_record["optimizer_success_reason"] = (
        "The selected Nelder-Mead run reported success; independent direct Fourier "
        "distance and tracked bracket guards are retained."
        if aligned["optimizer_success"] else
        "The selected Nelder-Mead run reported non-success; its stopping message, "
        "independent direct Fourier distance, and tracked bracket guards are retained.")
    alignment_record["selected_optimizer_message"] = aligned.get("optimizer_message")
    output = {
        "format": "bressloff-aligned-midpoint-v1",
        "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
        "implementation_status": "bounded D6/continuum-translation aligned midpoint diagnostic",
        "public_claim_level": "finite-grid diagnostic; no branch-connection inference",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "stability_claim_allowed": False, "gain": GAIN, "grid": {"spatial": N, "orientations": M},
        "validated_seed_report": "reports/bressloff-branch-angular.json", "input_seed_descriptors": descriptors,
        "independent_translation_check": independent,
        "alignment": alignment_record, "all_action_diagnostics": action_diagnostics,
        "aligned_endpoint": aligned_checks, "aligned_endpoint_relative_gap": endpoint_gap,
        "tracked_branch_zero_bounds": {"source": "reports/bressloff-branch-zero.json",
                                       "lower": float(tracked_distance["lower"]), "upper": float(tracked_distance["upper"]),
                                       "tolerance": bracket_tolerance,
                                       "computed_orbit_bracket_guard_passed": orbit_bracket_guard,
                                       "direct_endpoint_relative_gap": direct_endpoint_gap,
                                       "direct_endpoint_bracket_guard_passed": direct_bracket_guard},
        "reference_branch_zero_gap": REFERENCE_GAP,
        "reference_gap_difference": float(endpoint_gap["upper"] - REFERENCE_GAP),
        "seed_triads": {"positive": [float(x) for x in (h.waves.real @ fields["positive"].ravel() / fields["positive"].size)],
                        "switched": [float(x) for x in (h.waves.real @ fields["switched"].ravel() / fields["switched"].size)],
                        "alignment_denominator_direction": "candidate triad amplitudes; phase seed is angle(reference/candidate) solved against first two reciprocal wave vectors",
                        "denominator_values": aligned.get("denominator_values")},
        "trials": trials,
        "newton_step_limit": args.max_newton,
        "distance_table": [{"trial": key, "switched_fraction": trial["switched_fraction"],
                            "direct_to_positive": trial["direct_to_positive"]["relative_distance"],
                            "direct_to_switched": trial["direct_to_switched_original"]["relative_distance"]}
                           for key, trial in trials.items() if "direct_to_positive" in trial],
        "limits": ["No arrays are persisted by this diagnostic.",
                   "Failed Newton attempts are diagnostics, not evidence of absence.",
                   "No branch-connection, continuum, completeness, calibration, or stability claim follows."],
        "reproducible_cli": "python tools/bressloff_aligned_midpoint.py --repo-root . --input-dir Figure38-119/branch_angular --validated-report reports/bressloff-branch-angular.json --out reports/bressloff-aligned-midpoint.json --pause Figure38-123/PAUSE Figure38-124/PAUSE Figure38-125/PAUSE"
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--validated-report", type=Path, required=True)
    parser.add_argument("--branch-zero-report", type=Path, default=Path("reports/bressloff-branch-zero.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause", type=Path, nargs="+", required=True)
    parser.add_argument("--max-newton", type=int, default=12)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
