"""N45/M48 low-gain inversion-even mode-order diagnostic."""
import argparse
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.fft import fft2, fftshift, ifft2, ifftshift

GAINS = (0.02, 0.03, 0.04)
OVERLAP_THRESHOLD = 0.9
RESIDUAL_THRESHOLD = 1e-10
MODE_EIGEN_THRESHOLD = 1e-8
STATIONARY_THRESHOLD = 1e-12


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_pause(markers):
    present = [str(Path(p)) for p in markers if Path(p).exists()]
    if present:
        raise RuntimeError("pause marker present: " + ", ".join(present))


def memory_guard():
    try:
        import psutil
        available = int(psutil.virtual_memory().available)
    except ImportError:
        return None
    if available < 3 * 1024 ** 3:
        raise MemoryError("available memory below 3 GiB")
    return available


def normalized(vector):
    vector = np.asarray(vector, dtype=float).ravel()
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("nonfinite or zero mode")
    return vector / norm


def centered_fourier_pad(field, n):
    field = np.asarray(field, dtype=float)
    if field.shape[0] == n:
        return field.copy()
    spectrum = fftshift(fft2(field, axes=(0, 1), norm="forward"), axes=(0, 1))
    out = np.zeros((n, n, field.shape[2]), complex)
    keep = min(field.shape[0], n)
    old_start = field.shape[0] // 2 - keep // 2
    new_start = n // 2 - keep // 2
    out[new_start:new_start + keep, new_start:new_start + keep] = spectrum[old_start:old_start + keep, old_start:old_start + keep]
    return ifft2(ifftshift(out, axes=(0, 1)), axes=(0, 1), norm="forward").real


def exchange_physical(vector):
    vector = np.asarray(vector, dtype=float)
    n, n2, m = vector.shape
    if n != n2:
        raise ValueError("exchange requires square physical field")
    i = np.arange(n)[:, None, None]
    j = np.arange(n)[None, :, None]
    k = np.arange(m)[None, None, :]
    return vector[i, (-i - j) % n, (-k) % m]


def exchange_correlation(vector):
    vector = np.asarray(vector, dtype=float)
    exchanged = exchange_physical(vector) if vector.ndim == 3 else vector
    if vector.ndim != 3:
        exchanged = vector
    return float(np.sum(vector * exchanged) / max(np.linalg.norm(vector) ** 2, 1e-300))


def best_permutation(left, right, threshold=OVERLAP_THRESHOLD):
    left = [normalized(v) for v in left]
    right = [normalized(v) for v in right]
    if len(left) != len(right) or not left:
        raise ValueError("matching requires equal nonzero mode lists")
    matrix = np.asarray([[abs(float(a @ b)) for b in right] for a in left])
    permutations = itertools.permutations(range(len(left)))
    permutation = max(permutations, key=lambda p: sum(matrix[i, p[i]] for i in range(len(left))))
    chosen = [float(matrix[i, permutation[i]]) for i in range(len(left))]
    margins = []
    failures = []
    signed = []
    for i, j in enumerate(permutation):
        alternatives = [matrix[i, q] for q in range(len(left)) if q != j]
        margins.append(float(chosen[i] - max(alternatives, default=0.0)))
        if chosen[i] < threshold:
            failures.append(f"low_overlap_{i + 1}")
        if margins[i] <= 0:
            failures.append(f"nonunique_assignment_{i + 1}")
        signed.append(float(left[i] @ right[j]))
    return {"permutation": list(permutation), "overlaps": chosen,
            "overlap_matrix": matrix.tolist(), "assignment_margins": margins,
            "signed_mode_correlations": signed, "signed_exchange_correlations": signed,
            "threshold": threshold, "threshold_failures": failures,
            "accepted": not failures}


def qr_cosines(left, right):
    a = np.column_stack([normalized(v) for v in left])
    b = np.column_stack([normalized(v) for v in right])
    qa, ra = np.linalg.qr(a, mode="reduced")
    qb, rb = np.linalg.qr(b, mode="reduced")
    if min(np.abs(np.diag(ra))) <= 1e-12 or min(np.abs(np.diag(rb))) <= 1e-12:
        raise ValueError("decaying subspace is rank deficient")
    return np.linalg.svd(qa.T @ qb, compute_uv=False).tolist()


def reference_rows(report, gains):
    rows = {float(row["gain"]): row for row in report["states"] if row.get("grid") == "n45"}
    out = {}
    for gain in gains:
        if gain not in rows:
            raise ValueError(f"missing bridge reference at gain {gain}")
        row = rows[gain]
        out[gain] = {"source": row["source"],
                     "first_two_rates": [mode["rate"] for mode in row["modes"][:2]]}
    return out


def bridge_leading_references(report, gains):
    wanted = set(gains)
    rows = []
    for bracket in report.get("brackets", {}).get("n45", []):
        if bracket["left_gain"] in wanted and bracket["right_gain"] in wanted:
            rows.append({"left_gain": bracket["left_gain"], "right_gain": bracket["right_gain"],
                         "leading_overlap": bracket["overlaps"][0],
                         "leading_margin": bracket["assignment_margins"][0],
                         "classification": bracket["classification"]})
    return rows


def make_report(states, tracking, cli):
    return {"format": "bressloff-even-low-cluster-v1",
            "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
            "implementation_status": "bounded N45/M48 zero-shift four-mode inversion-even diagnostic",
            "public_claim_level": "finite-grid sampled evidence only; no exact crossing, sign-flip, branch, or global stability claim",
            "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
            "stability_claim_allowed": False, "branch_claim_allowed": False,
            "false_claim_flags": {"finite_grid_only": True, "no_exact_crossing": True,
                                   "no_sign_flip_claim": True, "unresolved_matches_preserved": True},
            "grid": {"n": 45, "m": 48, "shift": [0.0, 0.0], "gains": list(GAINS)},
            "method": "four leading inversion-even eigenpairs from independent 3N action; full retained 5N analytic and independent checks; absolute overlap matrices with best full permutation",
            "thresholds": {"stationary_residual_3N_and_5N": STATIONARY_THRESHOLD,
                           "full_retained_action_5N": RESIDUAL_THRESHOLD,
                           "mode_eigen_residual_3N": MODE_EIGEN_THRESHOLD,
                           "overlap_per_mode": OVERLAP_THRESHOLD},
            "states": states, "tracking": tracking,
            "conclusion": "The four-mode calculation tests whether a decaying mode changes order across 2%, 3%, and 4%. It quantifies rank assignment and retains any weak or rejected match; the sampled result does not establish an exact crossing, sign flip, or global stability statement.",
            "reproducible_cli": cli}


def run(args):
    markers = [Path(p) for p in args.pause_marker]
    if len(markers) != 2:
        raise ValueError("both Figure38-123 and Figure38-124 PAUSE markers are required")
    check_pause(markers); memory_guard()
    project_tools = Path(args.project_tools).resolve()
    sys.path.insert(0, str(project_tools))
    import bressloff_oversample as oversample
    import bressloff_positive_even as positive
    import bressloff_sectors as sectors
    import bressloff_transverse_arm as transverse

    odd_report = json.loads(Path(args.odd_report).read_text(encoding="utf-8"))
    bridge_report = json.loads(Path(args.bridge_report).read_text(encoding="utf-8"))
    refs = reference_rows(bridge_report, GAINS)
    root = Path(args.study_root)
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    status = Path(args.status); status.parent.mkdir(parents=True, exist_ok=True)
    states, vectors = [], []
    for index, gain in enumerate(GAINS, 1):
        check_pause(markers); memory_guard()
        status.write_text(f"pid={os.getpid()} phase=state index={index} gain={gain:.6f} results=running\n", encoding="utf-8")
        filename = f"positive-odd-n45-gain-{gain:.6f}.npy"
        source = root / "Figure38-123" / "positive_odd_extension" / filename
        actual = sha256(source)
        odd_matches = [row for row in odd_report["states"] if abs(float(row["target_excess_gain"]) - gain) < 1e-14]
        if len(odd_matches) != 1 or odd_matches[0]["input"]["sha256"] != actual:
            raise ValueError(f"odd-extension hash mismatch at gain {gain}")
        field = np.load(source, allow_pickle=False)
        if field.shape != (45, 45, 48) or not np.isfinite(field).all():
            raise ValueError("invalid N45 field")
        h = oversample.b.Hexagon("even", 45, 48, kernel="finite", bias=.01)
        p3, p5 = oversample.Padded(h, 135, gain), oversample.Padded(h, 225, gain)
        residuals = {"3N": {"stationary": float(np.max(abs(p3.rhs(field)))), "independent": float(np.max(abs(oversample.independent_rhs(p3, field))))},
                     "5N": {"stationary": float(np.max(abs(p5.rhs(field)))), "independent": float(np.max(abs(oversample.independent_rhs(p5, field))))}}
        amps = h.waves.conj() @ field.ravel() / field.size
        product = np.prod(amps)
        block = positive.Even(sectors.Field(p3, field), (0.0, 0.0))
        modes = block.modes(4)
        slope = positive.b.response(p5.lift(field), h.bias)[1]
        mode_rows, physical = [], []
        for rank, (rate, eig_error, spectral) in enumerate(modes, 1):
            delta3 = transverse.spectral_to_physical(spectral)
            delta5 = centered_fourier_pad(delta3, 225)
            retained = p5.project(delta5)
            analytic = p5.derivative(retained, slope)
            full_residual = float(np.linalg.norm(analytic - rate * retained) / np.linalg.norm(retained))
            _, observed, independent_residual = positive.probe_even(p5, field, rate, spectral)
            row = {"rank": rank, "rate": float(rate), "eigen_residual_3N": float(eig_error),
                   "physical_observed_rate_5N": float(observed),
                   "full_retained_action_residual_5N": full_residual,
                   "independent_action_residual_5N": float(independent_residual),
                   "exchange_correlation": exchange_correlation(delta3),
                   "inversion_even_residual": positive.periodic_even_residual(delta3),
                   "accepted": bool(eig_error < MODE_EIGEN_THRESHOLD and full_residual < RESIDUAL_THRESHOLD and independent_residual < RESIDUAL_THRESHOLD)}
            mode_rows.append(row); physical.append(normalized(delta3))
        rate_differences = [float(mode_rows[i]["rate"] - refs[gain]["first_two_rates"][i]) for i in range(2)]
        failures = [f"{grid}_{kind}" for grid, vals in residuals.items() for kind, value in vals.items() if value >= STATIONARY_THRESHOLD]
        failures += [f"mode_{row['rank']}" for row in mode_rows if not row["accepted"]]
        if max(abs(x) for x in rate_differences) >= 1e-10:
            failures.append("bridge_rate_mismatch")
        state = {"gain": gain, "x": float(amps[0].real), "y": float(amps[1].real), "z": float(amps[2].real),
                 "ratio_2x_over_y_plus_z": float(2 * amps[0].real / (amps[1].real + amps[2].real)),
                 "product_magnitude": float(abs(product)), "product_phase": float(np.angle(product)),
                 "source": {"path": f"Figure38-123/positive_odd_extension/{filename}", "sha256": actual, "shape": list(field.shape)},
                 "residuals": residuals, "bridge_reference": {"source_sha256": refs[gain]["source"]["sha256"],
                 "source_hash_match": bool(actual == refs[gain]["source"]["sha256"]),
                 "first_two_rates": refs[gain]["first_two_rates"], "rate_differences": rate_differences},
                 "modes": mode_rows, "threshold_failures": failures,
                 "accepted_controls": bool(not failures and product.real > 0 and amps[0].real > amps[1].real)}
        states.append(state); vectors.append(physical)
        status.write_text(f"pid={os.getpid()} phase=state-complete index={index} gain={gain:.6f} results=running\n", encoding="utf-8")
    tracking = []
    for left, right, lv, rv in zip(states, states[1:], vectors, vectors[1:]):
        assignment = best_permutation(lv, rv)
        assignment.update({"left_gain": left["gain"], "right_gain": right["gain"],
                           "signed_exchange_correlations": [[left["modes"][i]["exchange_correlation"], right["modes"][j]["exchange_correlation"]] for i, j in enumerate(assignment["permutation"])],
                           "decaying_subspace_qr_cosines": qr_cosines(lv[1:4], rv[1:4])})
        bridge = next((x for x in bridge_leading_references(bridge_report, GAINS) if x["left_gain"] == left["gain"] and x["right_gain"] == right["gain"]), None)
        if bridge:
            assignment["bridge_leading_overlap"] = bridge["leading_overlap"]
            assignment["bridge_leading_overlap_difference"] = assignment["overlaps"][0] - bridge["leading_overlap"]
            assignment["bridge_leading_margin"] = bridge["leading_margin"]
            assignment["bridge_classification_preserved"] = bridge["classification"]
        tracking.append(assignment)
    cli = "python tools/bressloff_even_low_cluster.py --study-root . --project-tools tools --odd-report reports/bressloff-positive-odd-extension.json --bridge-report reports/bressloff-positive-even-bridge.json --work-dir Figure38-124/even_low_cluster --status Figure38-124/even_low_cluster/status.txt --out reports/bressloff-even-low-cluster.json --pause-marker Figure38-123/PAUSE --pause-marker Figure38-124/PAUSE"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(make_report(states, tracking, cli), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"pid={os.getpid()} phase=complete states={len(states)} results=done\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True); parser.add_argument("--project-tools", type=Path, required=True)
    parser.add_argument("--odd-report", type=Path, required=True); parser.add_argument("--bridge-report", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True); parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True); parser.add_argument("--pause-marker", type=Path, action="append", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
