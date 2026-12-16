"""Sample leading inversion-even modes on the generated N63 positive arm."""

import argparse
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

FIVE_POINT_COEFFICIENTS = (1, -8, 0, 8, -1)
FIVE_POINT_OFFSETS = (-2, -1, 0, 1, 2)
TARGET_GAINS = (0.09, 0.095, 0.10)
STATIONARY_TOL = 1e-12
FULL_JACOBIAN_TOL = 1e-10
MODE_RESIDUAL_TOL = 1e-8


def pause_present(markers):
    return any(Path(marker).exists() for marker in markers)


def check_pause(markers):
    if pause_present(markers):
        raise RuntimeError("pause marker present")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def accepted_hash(actual, expected):
    if actual != expected:
        raise ValueError(f"input SHA256 mismatch: {actual} != {expected}")
    return True


def centered_fourier_pad(field, n):
    from scipy.fft import fft2, fftshift, ifft2, ifftshift
    field = np.asarray(field, dtype=float)
    if field.shape[0] == n:
        return field.copy()
    spectrum = fftshift(fft2(field, axes=(0, 1), norm="forward"), axes=(0, 1))
    out = np.zeros((n, n, field.shape[2]), dtype=complex)
    old = field.shape[0]
    keep = min(old, n)
    a = old // 2 - keep // 2
    c = n // 2 - keep // 2
    out[c:c + keep, c:c + keep] = spectrum[a:a + keep, a:a + keep]
    return ifft2(ifftshift(out, axes=(0, 1)), axes=(0, 1), norm="forward").real


def match_two_modes(previous, current, ambiguity_gap=.02):
    left = [np.asarray(v, dtype=float).ravel() for v in previous]
    right = [np.asarray(v, dtype=float).ravel() for v in current]
    matrix = np.asarray([[abs(float(a @ b)) / (np.linalg.norm(a) * np.linalg.norm(b))
                          for b in right] for a in left])
    permutation = max(itertools.permutations(range(2)), key=lambda p: sum(matrix[i, p[i]] for i in range(2)))
    overlaps = [float(matrix[i, permutation[i]]) for i in range(2)]
    ambiguous = [bool(overlaps[i] < .9 or overlaps[i] - matrix[i, 1 - permutation[i]] < ambiguity_gap)
                 for i in range(2)]
    return {"permutation": list(permutation), "overlaps": overlaps, "ambiguous": ambiguous,
            "overlap_matrix": matrix.tolist()}


def improved_response_probe(a, field, delta):
    """Fourth-order centered response quadrature, independent of the analytic derivative."""
    scale = 2e-4 / max(float(np.max(np.abs(delta))), 1e-300)
    values = []
    for coefficient, offset in zip(FIVE_POINT_COEFFICIENTS, FIVE_POINT_OFFSETS):
        if offset == 0:
            values.append(np.zeros_like(delta))
        else:
            from bressloff_oversample import independent_rhs
            values.append(coefficient * independent_rhs(a, field + offset * scale * delta))
    return sum(values) / (12. * scale)


def threshold_failures(metrics, stationary_tol=STATIONARY_TOL, jacobian_tol=FULL_JACOBIAN_TOL):
    failures = []
    for key in ("five_n_stationary", "five_n_independent", "seven_n_stationary", "seven_n_independent"):
        if not 0 <= metrics[key] < stationary_tol:
            failures.append(key)
    for key in ("full_jacobian_7n", "independent_jacobian_7n"):
        if not 0 <= metrics[key] < jacobian_tol:
            failures.append(key)
    return failures


def mode_row(positive, h, field, gain, rate, eigen_residual, vector, markers):
    from bressloff_oversample import Padded
    import bressloff_sectors as sectors
    import bressloff_transverse_arm as transverse
    check_pause(markers)
    p5 = Padded(h, 5 * h.n, gain)
    p7 = Padded(h, 7 * h.n, gain)
    delta5 = transverse.spectral_to_physical(vector)
    delta5 = np.asarray(delta5, dtype=float)
    delta7 = centered_fourier_pad(delta5, 7 * h.n)
    slope5 = positive.b.response(p5.lift(field), h.bias)[1]
    slope7 = positive.b.response(p7.lift(field), h.bias)[1]
    delta_h = p7.project(delta7)
    analytic5 = p5.derivative(delta_h, slope5)
    analytic7 = p7.derivative(delta_h, slope7)
    observed5 = float(np.sum(delta_h * analytic5) / np.sum(delta_h ** 2))
    full_defect = float(np.linalg.norm(analytic7 - rate * delta_h) / np.linalg.norm(delta_h))
    independent7 = improved_response_probe(p7, field, delta_h)
    independent_defect = float(np.linalg.norm(independent7 - rate * delta_h) / np.linalg.norm(delta_h))
    parity = transverse.parity_metrics(delta5)
    spectrum = np.fft.fftshift(np.fft.fft2(delta5, axes=(0, 1), norm="forward"), axes=(0, 1))
    return {"rate": float(rate), "eigen_residual": float(eigen_residual),
            "physical_observed_rate_5n": observed5,
            "full_jacobian_residual_7n": full_defect,
            "independent_jacobian_residual_7n": independent_defect,
            "exchange_character": parity,
            "block_action_exchange_commutator": transverse.block_action_exchange_commutator(
                positive.Even(sectors.Field(p5, field), (0., 0.)), vector),
            "centered_support_leakage": transverse.centered_diagonal_leakage(spectrum),
            "shape_difference_share": positive.shape_difference_share(h.waves.real, delta5),
            "inversion_even_residual": positive.periodic_even_residual(delta5)}


def load_comparison(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return next(row for row in data["checks"] if row.get("n") == 63 and row.get("m") == 48
                and row.get("arm") == "large" and abs(row.get("excess", -1.) - .1) < 1e-12)


def make_report(states, tracking, comparison, cli):
    rates = [row["tracked_rates"][0] for row in states]
    return {"format": "bressloff-positive-even-high-v1", "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": "bounded N63 inversion-even shape diagnostic with 5N modes and 7N Jacobian checks",
            "public_claim_level": "finite-grid sampled evidence only; no global branch or stability claim",
            "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
            "stability_claim_allowed": False, "kernel": "finite", "bias": .01, "orientations": 48,
            "parity": "inversion-even", "sample_gains": list(TARGET_GAINS),
            "mode_policy": "leading two modes are found independently at each gain and then overlap-tracked; no 1.72% anchor is assumed",
            "thresholds": {"stationary_residual_5N_and_7N": STATIONARY_TOL, "full_jacobian_action_7N": FULL_JACOBIAN_TOL},
            "states": states, "tracking": tracking, "n63_large_x_comparison_at_10_percent": comparison,
            "key_finding": {"tracked_first_mode_rates": rates, "sign_on_samples": "positive" if all(x > 0 for x in rates) else "mixed",
                            "growth_persists_on_samples": bool(len(rates) == len(TARGET_GAINS)
                                and all(row["accepted_controls"] for row in states)
                                and len(tracking) == len(rates) - 1
                                and all(not link["ambiguous"][0] for link in tracking)
                                and all(x > 0 for x in rates)),
                            "growth_rate_increases_end_to_end": bool(rates and rates[-1] > rates[0]),
                            "interpretation": "sampled rates only; mode identity is overlap-defined across these three gains"},
            "conclusion": "These three N63 positive-phase X>Y samples provide finite-grid inversion-even diagnostics only; they do not establish continuation across the gain gap or global stability.",
            "limits": ["Only the three supplied generated states are tested.", "Mode tracking is internal to these samples and does not assume correspondence to a 1.72% state.", "Threshold failures are retained per state; no failed control is silently accepted."],
            "reproducible_cli": cli}


def run(args):
    markers = [Path(p) for p in args.pause_marker]
    check_pause(markers)
    sys.path.insert(0, str(Path(args.project_tools).resolve()))
    import bressloff_connection as connection
    import bressloff_oversample as oversample
    import bressloff_positive_even as positive
    import bressloff_sectors as sectors
    import bressloff_transverse_arm as transverse
    del connection
    base = Path(args.study_root)
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    status = Path(args.status); status.parent.mkdir(parents=True, exist_ok=True)
    expected_hashes = {0.09: "94796e9626e44e7e7875ebd26f383a29ed30458897aabea462e4f82630308aec",
                      0.095: "35555ad9ace9798c96876e6ad23898c4739ca60d8af0a945268a6002734acb47",
                      0.10: "75112be8a82c4223c053b0d632ef0584a97bc1539e1e34bd6c8de59a41bf0524"}
    rows = []
    vectors = []
    for index, gain in enumerate(TARGET_GAINS, 1):
        check_pause(markers)
        status.write_text(f"pid={os.getpid()} phase=state index={index} gain={gain:.6f} results=running\n", encoding="utf-8")
        source = base / "Figure38-123" / "positive_odd_quadrature" / f"positive-odd-n63-gain-{gain:.6f}.npy"
        actual = sha256(source); accepted_hash(actual, expected_hashes[gain])
        field = np.load(source, allow_pickle=False)
        h = oversample.b.Hexagon("even", 63, 48, kernel="finite", bias=.01)
        p5, p7 = oversample.Padded(h, 315, gain), oversample.Padded(h, 441, gain)
        controls = {"5": {"stationary": float(np.max(abs(p5.rhs(field)))), "independent": float(np.max(abs(oversample.independent_rhs(p5, field))))},
                    "7": {"stationary": float(np.max(abs(p7.rhs(field)))), "independent": float(np.max(abs(oversample.independent_rhs(p7, field))))}}
        amps = h.waves.conj() @ field.ravel() / field.size
        phase = float(np.angle(np.prod(amps)))
        positive_phase = bool(np.prod(amps).real > 0 and abs(phase) < 1e-8)
        x_gt_y = bool(amps[0].real > amps[1].real)
        block = positive.Even(sectors.Field(p5, field), (0., 0.))
        modes = block.modes(2)
        mode_rows = [mode_row(positive, h, field, gain, rate, error, vector, markers)
                     for rate, error, vector in modes]
        mode_vectors = [transverse.spectral_to_physical(v).ravel() for _, _, v in modes]
        metrics = {"five_n_stationary": controls["5"]["stationary"], "five_n_independent": controls["5"]["independent"],
                   "seven_n_stationary": controls["7"]["stationary"], "seven_n_independent": controls["7"]["independent"],
                   "full_jacobian_7n": max(x["full_jacobian_residual_7n"] for x in mode_rows),
                   "independent_jacobian_7n": max(x["independent_jacobian_residual_7n"] for x in mode_rows)}
        failures = threshold_failures(metrics)
        row = {"gain": gain, "x": float(amps[0].real), "y": float(amps[1].real), "z": float(amps[2].real),
               "ratio_2x_over_y_plus_z": float(2 * amps[0].real / (amps[1].real + amps[2].real)),
               "product_magnitude": float(abs(np.prod(amps))), "product_phase": phase,
               "positive_phase": positive_phase, "x_gt_y": x_gt_y,
               "source": {"path": f"Figure38-123/positive_odd_quadrature/{source.name}", "sha256": actual},
               "residuals": controls, "modes": mode_rows, "threshold_failures": failures,
               "accepted_controls": bool(positive_phase and x_gt_y and not failures)}
        rows.append(row); vectors.append(mode_vectors)
    tracking = []
    for index in range(1, len(rows)):
        left = vectors[index - 1]
        right = vectors[index]
        match = match_two_modes(left, right)
        rows[index]["tracked_rates"] = [rows[index]["modes"][j]["rate"] for j in match["permutation"]]
        tracking.append({"left_gain": rows[index - 1]["gain"], "right_gain": rows[index]["gain"], **match})
    rows[0]["tracked_rates"] = [x["rate"] for x in rows[0]["modes"]]
    reference = load_comparison(args.beyond_report)
    at10 = rows[-1]
    comparison = {"reference_excess": reference["excess"], "reference_arm": reference["arm"], "reference_grid": [reference["n"], reference["m"]],
                  "reference_x": reference["x"], "reference_y": reference["y"], "reference_ratio": reference["ratio"],
                  "sample_x_minus_reference": at10["x"] - reference["x"], "sample_y_minus_reference": at10["y"] - reference["y"],
                  "sample_ratio_minus_reference": at10["ratio_2x_over_y_plus_z"] - reference["ratio"],
                  "comparison_note": "+10% X/Y is compared only to the existing N63 large-X check at excess 0.1; it is not a mode-identity claim."}
    cli = "python tools/bressloff_positive_even_high.py --study-root . --project-tools tools --work-dir scratch --status scratch/status.txt --out reports/bressloff-positive-even-high.json --beyond-report reports/bressloff-beyond.json --pause-marker Figure38-122/PAUSE --pause-marker Figure38-123/PAUSE"
    report = make_report(rows, tracking, comparison, cli)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"pid={os.getpid()} phase=complete states={len(rows)} results=done\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--project-tools", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--beyond-report", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path, action="append", default=[])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
