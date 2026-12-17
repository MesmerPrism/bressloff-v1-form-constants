"""Generated-data bridge diagnostic for the sampled positive X>Y arm."""
import argparse
import hashlib
import importlib.util
import itertools
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

STATIONARY_TOL = 1e-12
JACOBIAN_TOL = 1e-10
MODE_TOL = 1e-10
MIN_LEADING_ADJACENT_OVERLAP = 0.9
MIN_LEADING_CROSS_GRID_OVERLAP = 0.9
HASHES = {
    "n45/0.017199": "b9e6dbe16957b7411b81748a8ec4b8f4541ef87dc93f67c20679323e28b8da5e",
    "n45/0.020000": "3854409e9ab17c6989310aab1abd088852625a489ee2186b028d4013ec0d7bcb",
    "n45/0.030000": "8451d6e9629d711f911585bb2d7f3ea79159fc65f7ba20ac4c9e28ee9e134615",
    "n45/0.040000": "e9127ebbf912f37bdcaa8d2bac8d51474533b7ccad0260d68666822814ad0ac8",
    "n45/0.050000": "8642b71c812d25037a06a11622c6c1ddf96818835a236d2906b0d7ac2da83117",
    "n45/0.060000": "f3add75f081fa64dd0b51aec2f2dc352810a5510caf80fc0098b4b4afb0a5572",
    "n63/0.060000": "96bc101f3e3832bf7366466f4b04174ebf7616447f4b73d524fdcc05e04162d7",
    "n63/0.070000": "fe213fa83d64a80b910fba8490ff388543e8d30ee39ae4216f846a7ad8d8ec50",
    "n63/0.080000": "94e6b752cdce49bf5c0614af9a5fbc3b705dcf540e7258a35bf8e0d571653098",
    "n63/0.090000": "5a55198f03f8d1b84602217d3a34ec09abb6b16d658ebaa66f7e49c82642c2a4",
}
INSTALLED_N63_9_REFERENCE = {
    "path": "Figure38-123/positive_odd_quadrature/positive-odd-n63-gain-0.090000.npy",
    "sha256": "94796e9626e44e7e7875ebd26f383a29ed30458897aabea462e4f82630308aec",
    "leading_rate_5n": 0.0034445760955034953,
}
EXACT_N45_ANCHOR_GAIN = 0.017199455747998037


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def accepted_hash(actual, expected):
    if actual.lower() != expected.lower():
        raise ValueError(f"input SHA256 mismatch: {actual} != {expected}")
    return True


def pause_present(markers):
    return any(Path(marker).exists() for marker in markers)


def check_pause(markers):
    if pause_present(markers):
        raise RuntimeError("pause marker present")


def memory_guard():
    if os.name == "nt":
        import ctypes
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                        ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                        ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                        ("avail_extended", ctypes.c_ulonglong)]
        status = Status(); status.length = ctypes.sizeof(Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise RuntimeError("could not read available memory")
        available = status.avail_phys / (1024 ** 3)
    else:
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024 ** 3)
    if available < 3.0:
        raise RuntimeError(f"available memory below 3 GiB: {available:.3f}")


def centered_fourier_pad(field, n):
    from scipy.fft import fft2, fftshift, ifft2, ifftshift
    field = np.asarray(field, dtype=float)
    if field.shape[0] == n:
        return field.copy()
    old = field.shape[0]
    keep = min(old, n)
    source = fftshift(fft2(field, axes=(0, 1), norm="forward"), axes=(0, 1))
    target = np.zeros((n, n, field.shape[2]), dtype=complex)
    a, c = old // 2 - keep // 2, n // 2 - keep // 2
    target[c:c + keep, c:c + keep] = source[a:a + keep, a:a + keep]
    return ifft2(ifftshift(target, axes=(0, 1)), axes=(0, 1), norm="forward").real


def normalized(vector):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("mode vector is not finite and nonzero")
    return vector / norm


def overlap_assignment(left, right):
    """Assign phase-invariant normalized vectors and report the full 2x2 evidence."""
    left = [normalized(value).ravel() for value in left]
    right = [normalized(value).ravel() for value in right]
    if len(left) != 2 or len(right) != 2 or any(a.size != right[0].size for a in left + right):
        raise ValueError("two matched mode pairs with equal dimensions are required")
    matrix = np.asarray([[abs(float(a @ b)) for b in right] for a in left])
    permutation = max(itertools.permutations(range(2)), key=lambda p: sum(matrix[i, p[i]] for i in range(2)))
    overlaps = [float(matrix[i, permutation[i]]) for i in range(2)]
    margins = [float(overlaps[i] - matrix[i, 1 - permutation[i]]) for i in range(2)]
    return {"permutation": list(permutation), "overlap_matrix": matrix.tolist(),
            "overlaps": overlaps, "assignment_margins": margins}


def assert_overlap_controls(states, adjacent, cross_grid, n63_resolution, adjacent_tol, cross_tol):
    failed_states = [row["gain"] for row in states if not row.get("accepted_controls")]
    if failed_states:
        raise ValueError(f"overlap replay has failed sampled controls: {failed_states}")
    for label, records, threshold in (("adjacent", adjacent, adjacent_tol),
                                      ("cross_grid", [cross_grid], cross_tol),
                                      ("n63_3n_5n", [n63_resolution], adjacent_tol)):
        for record in records:
            overlaps = record.get("overlaps", [])
            margins = record.get("assignment_margins", [])
            if len(overlaps) != 2 or len(margins) != 2 or not all(np.isfinite(overlaps + margins)):
                raise ValueError(f"{label} overlap evidence is missing or nonfinite")
            if record["permutation"][0] != 0 or overlaps[0] < threshold or margins[0] <= 0:
                raise ValueError(f"{label} leading overlap control failed: {record}")


def adjacent_diagnostics(rows, state_vectors, grid):
    records = []
    indices = [i for i, row in enumerate(rows) if row["grid"] == grid]
    for left_index, right_index in zip(indices, indices[1:]):
        assignment = overlap_assignment(state_vectors[left_index], state_vectors[right_index])
        left_rate = rows[left_index]["modes"][0]["rate"]
        right_rate = rows[right_index]["modes"][assignment["permutation"][0]]["rate"]
        records.append({"grid": grid, "left_gain": rows[left_index]["gain"], "right_gain": rows[right_index]["gain"],
                        "left_rate": left_rate, "right_rate": right_rate,
                        "classification": "no_sign_change" if left_rate * right_rate >= 0 else "sampled_sign_bracket",
                        **assignment})
    return records


def validate_exact_anchor(study_root):
    report_path = Path(study_root) / "reports" / "bressloff-positive-odd-extension.json"
    if not report_path.exists():
        raise ValueError("generated source report for the exact anchor gain is missing")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    matches = [row for row in report.get("states", [])
               if row.get("input", {}).get("path") == "Figure38-123/positive_odd_extension/positive-odd-n45-gain-0.017199.npy"]
    if len(matches) != 1 or matches[0].get("target_excess_gain") != EXACT_N45_ANCHOR_GAIN:
        raise ValueError("exact 0.017199455747998037 anchor gain does not match the generated source report")
    if matches[0]["input"].get("sha256") != HASHES["n45/0.017199"]:
        raise ValueError("exact anchor source report hash does not match the accepted field hash")
    return {"gain": EXACT_N45_ANCHOR_GAIN, "source_sha256": matches[0]["input"]["sha256"],
            "rounded_filename_gain": 0.017199}


def corrected_field(study_root):
    path = Path(study_root) / INSTALLED_N63_9_REFERENCE["path"]
    accepted_hash(sha256(path), INSTALLED_N63_9_REFERENCE["sha256"])
    return np.load(path, allow_pickle=False)


def bracket_record(pairs):
    records = []
    for left, right, overlap in pairs:
        if left * right >= 0:
            classification = "no_sign_change"
        elif overlap is None or not np.isfinite(overlap) or overlap < .9:
            classification = "failed_overlap"
        else:
            classification = "sampled_sign_bracket"
        records.append({"left_rate": float(left), "right_rate": float(right),
                        "tracked_overlap": None if overlap is None else float(overlap), "classification": classification})
    return records


def independent_response_probe(oversample, operator, field, delta):
    scale = 2e-4 / max(float(np.max(np.abs(delta))), 1e-300)
    values = []
    for coefficient, offset in ((1, -2), (-8, -1), (0, 0), (8, 1), (-1, 2)):
        if offset == 0:
            values.append(np.zeros_like(delta))
        else:
            values.append(coefficient * oversample.independent_rhs(operator, field + offset * scale * delta))
    return sum(values) / (12. * scale)


def mode_check(positive, sectors, transverse, oversample, h, field, gain, rate, error, vector, markers):
    check_pause(markers)
    p5 = oversample.Padded(h, 5 * h.n, gain)
    delta3 = np.asarray(transverse.spectral_to_physical(vector), dtype=float)
    delta5 = centered_fourier_pad(delta3, 5 * h.n)
    slope5 = positive.b.response(p5.lift(field), h.bias)[1]
    lifted = p5.project(delta5)
    analytic = p5.derivative(lifted, slope5)
    observed = float(np.sum(lifted * analytic) / np.sum(lifted ** 2))
    defect = float(np.linalg.norm(analytic - rate * lifted) / np.linalg.norm(lifted))
    independent = independent_response_probe(oversample, p5, field, lifted)
    independent_defect = float(np.linalg.norm(independent - rate * lifted) / np.linalg.norm(lifted))
    return {"rate": float(rate), "eigen_residual_3n": float(error),
            "physical_observed_rate_5n": observed,
            "analytic_jacobian_residual_5n": defect,
            "independent_jacobian_residual_5n": independent_defect,
            "exchange_character": transverse.parity_metrics(delta3),
            "exchange_correlation": float(np.sum(delta3 * transverse.exchange_physical(delta3)) / np.sum(delta3 ** 2)),
            "centered_support_leakage": transverse.centered_diagonal_leakage(np.fft.fftshift(np.fft.fft2(delta3, axes=(0, 1)), axes=(0, 1))),
            "inversion_even_residual": positive.periodic_even_residual(delta3),
            "accepted": bool(error < MODE_TOL and defect < MODE_TOL and independent_defect < MODE_TOL)}


def make_report(states, comparisons, brackets, cli, anchor):
    return {
        "format": "bressloff-positive-even-bridge-v1",
        "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
        "implementation_status": "bounded generated-data bridge diagnostic across N45/N63 positive X>Y samples",
        "public_claim_level": "finite-grid sampled evidence only; no branch proof or global stability claim",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "stability_claim_allowed": False, "branch_claim_allowed": False, "finite_grid_only": True,
        "kernel": "finite", "bias": .01, "orientations": 48, "parity": "inversion-even",
        "mode_policy": "leading two modes from independent 3N eigenpairs, checked by analytic and independent 5N actions",
        "thresholds": {"stationary_residual_3N_and_5N": STATIONARY_TOL,
                       "mode_residual_3N_and_5N": MODE_TOL,
                       "leading_adjacent_overlap": MIN_LEADING_ADJACENT_OVERLAP,
                       "leading_cross_grid_overlap": MIN_LEADING_CROSS_GRID_OVERLAP},
        "exact_anchor_gain_check": anchor,
        "states": states, "comparisons": comparisons, "brackets": brackets,
        "conclusion": "The leading perturbation grows at each sampled gain. Its measured overlaps give no branch proof between samples.",
        "limits": ["The saved stationary fields were compared without solving again.",
                   "The 6% comparison uses centered Fourier transfer between N45 and N63 fields.",
                   "The 9% comparison is a matched N63 quadrature control against the installed positive-even-high result.",
                   "Failed overlap/sign brackets remain labelled and are not promoted to branch evidence."],
        "reproducible_cli": cli}


def run(args):
    markers = [Path(p) for p in args.pause_marker]
    check_pause(markers)
    memory_guard()
    sys.path.insert(0, str(Path(args.project_tools).resolve()))
    import bressloff_oversample as oversample
    import bressloff_positive_even as positive
    import bressloff_sectors as sectors
    import bressloff_transverse_arm as transverse
    high_spec = importlib.util.spec_from_file_location("installed_positive_even_high", Path(args.project_tools) / "bressloff_positive_even_high.py")
    high_solver = importlib.util.module_from_spec(high_spec)
    high_spec.loader.exec_module(high_solver)
    work, status = Path(args.work_dir), Path(args.status)
    work.mkdir(parents=True, exist_ok=True); status.parent.mkdir(parents=True, exist_ok=True)
    anchor = validate_exact_anchor(Path(args.project_tools).resolve().parent)
    sources = []
    for gain in (EXACT_N45_ANCHOR_GAIN, .02, .03, .04, .05, .06):
        sources.append(("n45", gain, Path(args.study_root) / "Figure38-123" / "positive_odd_extension" / f"positive-odd-n45-gain-{gain:.6f}.npy"))
    for gain in (.06, .07, .08, .09):
        sources.append(("n63", gain, Path(args.study_root) / "Figure38-123" / "positive_odd_refined" / f"positive-odd-refined-n63-gain-{gain:.6f}.npy"))
    rows = []
    state_vectors = []
    for index, (grid, gain, source) in enumerate(sources, 1):
        check_pause(markers); memory_guard(); status.write_text(f"pid={os.getpid()} phase=state index={index} gain={gain} results=running\n", encoding="utf-8")
        key = f"{grid}/{gain:.6f}"; actual = sha256(source); accepted_hash(actual, HASHES[key])
        field = np.load(source, allow_pickle=False); n = field.shape[0]
        h = oversample.b.Hexagon("even", n, 48, kernel="finite", bias=.01)
        amps = h.waves.conj() @ field.ravel() / field.size; product = np.prod(amps)
        residuals = {}
        for multiple in (3, 5):
            pad = oversample.Padded(h, multiple * n, gain)
            residuals[str(multiple)] = {"stationary": float(np.max(abs(pad.rhs(field)))),
                                        "independent": float(np.max(abs(oversample.independent_rhs(pad, field))))}
        block = positive.Even(sectors.Field(oversample.Padded(h, 3 * n, gain), field), (0., 0.))
        mode_rows = []
        physical_vectors = []
        try:
            modes = block.modes(2)
            for rate, error, vector in modes:
                mode_rows.append(mode_check(positive, sectors, transverse, oversample, h, field, gain, rate, error, vector, markers))
                physical_vectors.append(normalized(transverse.spectral_to_physical(vector)))
        except (ArithmeticError, RuntimeError, ValueError) as error:
            mode_rows = [{"failure": {"type": type(error).__name__, "message": str(error)}}]
        failures = []
        for multiple, checks in residuals.items():
            for name, value in checks.items():
                if value >= STATIONARY_TOL: failures.append(f"{multiple}N_{name}")
        for rank, mode in enumerate(mode_rows, 1):
            if "failure" in mode or not mode.get("accepted", False): failures.append(f"mode_{rank}")
        row = {"grid": grid, "gain": gain, "x": float(amps[0].real), "y": float(amps[1].real), "z": float(amps[2].real),
               "ratio_2x_over_y_plus_z": float(2 * amps[0].real / (amps[1].real + amps[2].real)),
               "product_magnitude": float(abs(product)), "product_phase": float(np.angle(product)),
               "positive_phase": bool(product.real > 0 and abs(np.angle(product)) < 1e-8), "x_gt_y": bool(amps[0].real > amps[1].real),
               "source": {"path": f"Figure38-123/{'positive_odd_extension' if grid == 'n45' else 'positive_odd_refined'}/{source.name}", "sha256": actual, "shape": list(field.shape)},
               "residuals": residuals, "modes": mode_rows, "threshold_failures": failures,
               "accepted_controls": bool(not failures and product.real > 0 and amps[0].real > amps[1].real)}
        rows.append(row)
        state_vectors.append(physical_vectors)
    failed_controls = [row["gain"] for row in rows if not row.get("accepted_controls")]
    if failed_controls:
        raise ValueError(f"overlap replay stopped: missing or failed controls at gains {failed_controls}")
    adjacent = {"n45": adjacent_diagnostics(rows, state_vectors, "n45"),
                "n63": adjacent_diagnostics(rows, state_vectors, "n63")}
    n45_six = next(i for i, row in enumerate(rows) if row["grid"] == "n45" and abs(row["gain"] - .06) < 1e-12)
    n63_six = next(i for i, row in enumerate(rows) if row["grid"] == "n63" and abs(row["gain"] - .06) < 1e-12)
    cross_grid = overlap_assignment([centered_fourier_pad(vector, 63) for vector in state_vectors[n45_six]], state_vectors[n63_six])
    cross_grid.update({"kind": "n45_to_n63_6_percent", "from": "N45", "to": "N63", "gain": .06})
    comparisons = [{"kind": "fourier_transfer_6_percent", "from": "N45", "to": "N63",
                    "field_relative_difference": float(np.linalg.norm(centered_fourier_pad(np.load(sources[5][2], allow_pickle=False), 63) - np.load(sources[6][2], allow_pickle=False)) / np.linalg.norm(np.load(sources[6][2], allow_pickle=False))),
                    "mode_overlap": cross_grid,
                    "note": "resolution transfer only; not a continuation proof"}]
    bridge_state = next(x for x in rows if x["grid"] == "n63" and abs(x["gain"] - .09) < 1e-12)
    n63_nine = next(i for i, row in enumerate(rows) if row["grid"] == "n63" and abs(row["gain"] - .09) < 1e-12)
    n63_h = oversample.b.Hexagon("even", 63, 48, kernel="finite", bias=.01)
    n63_field = corrected_field(args.study_root)
    high_block = positive.Even(sectors.Field(oversample.Padded(n63_h, 5 * 63, .09), n63_field), (0., 0.))
    high_modes = high_block.modes(2)
    five_vectors = [normalized(transverse.spectral_to_physical(vector)) for _, _, vector in high_modes]
    high_checks = [high_solver.mode_row(positive, n63_h, n63_field, .09, rate, error, vector, markers)
                   for rate, error, vector in high_modes]
    n63_resolution = overlap_assignment(state_vectors[n63_nine], five_vectors)
    n63_resolution.update({"kind": "n63_3n_to_5n_9_percent", "gain": .09, "eigen_grid": "3N", "check_grid": "5N", "solver": "installed positive-even-high mode_row", "independent_5n_checks": high_checks})
    comparisons.append({"kind": "matched_quadrature_9_percent", "bridge_source": bridge_state["source"],
                        "installed_positive_even_high": INSTALLED_N63_9_REFERENCE,
                        "bridge_leading_rate_5n": bridge_state["modes"][0].get("physical_observed_rate_5n"),
                        "rate_difference": bridge_state["modes"][0].get("physical_observed_rate_5n", float("nan")) - INSTALLED_N63_9_REFERENCE["leading_rate_5n"],
                        "mode_overlap_3n_to_5n": n63_resolution,
                        "note": "matched control comparison; no identity or branch claim"})
    brackets = {"n45": [{k: record[k] for k in ("left_gain", "right_gain", "left_rate", "right_rate", "classification", "overlaps", "assignment_margins", "overlap_matrix", "permutation")} for record in adjacent["n45"]],
                "n63": [{k: record[k] for k in ("left_gain", "right_gain", "left_rate", "right_rate", "classification", "overlaps", "assignment_margins", "overlap_matrix", "permutation")} for record in adjacent["n63"]]}
    assert_overlap_controls(rows, adjacent["n45"] + adjacent["n63"], cross_grid, n63_resolution,
                            MIN_LEADING_ADJACENT_OVERLAP, MIN_LEADING_CROSS_GRID_OVERLAP)
    cli = "python tools/bressloff_positive_even_bridge.py --study-root . --project-tools tools --work-dir scratch --status scratch/status.txt --out reports/bressloff-positive-even-bridge.json --pause-marker Figure38-123/PAUSE --pause-marker Figure38-124/PAUSE"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(make_report(rows, comparisons, brackets, cli, anchor), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"pid={os.getpid()} phase=complete states={len(rows)} results=done\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, required=True); parser.add_argument("--project-tools", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True); parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path, action="append", required=True)
    run(parser.parse_args())
