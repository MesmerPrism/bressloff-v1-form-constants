"""Bounded N81/N63 four-mode inversion-even bandwidth diagnostic for Figure38-124."""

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
from scipy.fft import fft2, fftshift, ifft2, ifftshift

TARGET_GAINS = (0.09, 0.095, 0.10)
RETAINED_N = 81
FIELD_DIRECTORY = "Figure38-124/positive_odd_bandwidth"
EXPECTED = {
    0.09: "2cff25edb8810d2ddef02d097f5d0819e3bee4851259dfe40c74649199297b9c",
    0.095: "a3b39f9a1810bd96a2af9bb12cbe15f8d63da7564e25c39abaee498823ac8437",
    0.10: "9eadac25efa6f7750e4a2d23710fd1bc0224c8f577742533181041649101f110",
}
N63_EXPECTED = {
    0.09: "94796e9626e44e7e7875ebd26f383a29ed30458897aabea462e4f82630308aec",
    0.095: "35555ad9ace9798c96876e6ad23898c4739ca60d8af0a945268a6002734acb47",
    0.10: "75112be8a82c4223c053b0d632ef0584a97bc1539e1e34bd6c8de59a41bf0524",
}
FULL_RESIDUAL_TOL = 1e-10
MODE_RESIDUAL_TOL = 1e-8


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def centered_fourier_pad(field, n):
    field = np.asarray(field, dtype=float)
    if field.shape[0] == n:
        return field.copy()
    spectrum = fftshift(fft2(field, axes=(0, 1), norm="forward"), axes=(0, 1))
    out = np.zeros((n, n, field.shape[2]), complex)
    old = field.shape[0]
    keep = min(old, n)
    a = old // 2 - keep // 2
    c = n // 2 - keep // 2
    out[c:c + keep, c:c + keep] = spectrum[a:a + keep, a:a + keep]
    return ifft2(ifftshift(out, axes=(0, 1)), axes=(0, 1), norm="forward").real


def check_pause(markers):
    present = [str(Path(p)) for p in markers if Path(p).exists()]
    if present:
        raise RuntimeError("pause marker present: " + ", ".join(present))


def all_four_assignments(left, right):
    """Return the best one-to-one assignment and the complete 4x4 matrix."""
    left = [np.asarray(v, dtype=float).ravel() for v in left]
    right = [np.asarray(v, dtype=float).ravel() for v in right]
    if len(left) != 4 or len(right) != 4:
        raise ValueError("exactly four modes are required")
    matrix = np.asarray([[abs(float(a @ b)) / (np.linalg.norm(a) * np.linalg.norm(b))
                          for b in right] for a in left])
    permutation = max(itertools.permutations(range(4)), key=lambda p: sum(matrix[i, p[i]] for i in range(4)))
    chosen = [float(matrix[i, permutation[i]]) for i in range(4)]
    return {"permutation": list(permutation), "overlaps": chosen,
            "overlap_matrix": matrix.tolist(),
            "row_margin": [float(chosen[i] - max(matrix[i, j] for j in range(4) if j != permutation[i])) for i in range(4)],
            "ambiguous": [bool(chosen[i] < .9 or chosen[i] - max(matrix[i, j] for j in range(4) if j != permutation[i]) < .02) for i in range(4)]}


def normalized_fourier_transfer(left, right):
    """Compare different spatial grids through their shared centered Fourier bins."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.ndim != 3 or right.ndim != 3 or left.shape[2] != right.shape[2]:
        raise ValueError("fourier transfer requires two (N,N,M) mode arrays")
    n = min(left.shape[0], right.shape[0])
    left_hat = fftshift(fft2(left, axes=(0, 1), norm="ortho"), axes=(0, 1))
    right_hat = fftshift(fft2(right, axes=(0, 1), norm="ortho"), axes=(0, 1))
    def crop(value):
        start = value.shape[0] // 2 - n // 2
        return value[start:start + n, start:start + n]
    left_hat, right_hat = crop(left_hat), crop(right_hat)
    left_hat = left_hat / max(np.linalg.norm(left_hat), 1e-300)
    right_hat = right_hat / max(np.linalg.norm(right_hat), 1e-300)
    return abs(np.einsum("ijk,ijk->", left_hat.conj(), right_hat))


def fourier_transfer_assignment(left, right):
    matrix = np.asarray([[float(normalized_fourier_transfer(a, b)) for b in right] for a in left])
    permutation = max(itertools.permutations(range(4)), key=lambda p: sum(matrix[i, p[i]] for i in range(4)))
    chosen = [float(matrix[i, permutation[i]]) for i in range(4)]
    return {"permutation": list(permutation), "overlaps": chosen, "overlap_matrix": matrix.tolist(),
            "row_margin": [float(chosen[i] - max(matrix[i, j] for j in range(4) if j != permutation[i])) for i in range(4)],
            "ambiguous": [bool(chosen[i] < .9 or chosen[i] - max(matrix[i, j] for j in range(4) if j != permutation[i]) < .02) for i in range(4)]}


def subspace_singular_values(left, right, cluster_indices=(1, 2), rank_tol=1e-12):
    """Principal-angle cosines after thin QR of the selected physical modes."""
    if len(left) != 4 or len(right) != 4:
        raise ValueError("four modes are required before cluster selection")
    if tuple(cluster_indices) != (1, 2):
        raise ValueError("the near-neighbor cluster is fixed to zero-based ranks [1, 2]")
    left_matrix = np.column_stack([np.asarray(left[i], dtype=float).ravel() for i in cluster_indices])
    right_matrix = np.column_stack([np.asarray(right[i], dtype=float).ravel() for i in cluster_indices])
    if not np.isfinite(left_matrix).all() or not np.isfinite(right_matrix).all():
        raise ValueError("nonfinite physical cluster vector")
    q_left, r_left = np.linalg.qr(left_matrix, mode="reduced")
    q_right, r_right = np.linalg.qr(right_matrix, mode="reduced")
    scale_left = max(float(np.max(np.abs(np.diag(r_left)))), 1e-300)
    scale_right = max(float(np.max(np.abs(np.diag(r_right)))), 1e-300)
    if (np.min(np.abs(np.diag(r_left))) / scale_left <= rank_tol or
            np.min(np.abs(np.diag(r_right))) / scale_right <= rank_tol):
        raise ValueError("rank-deficient physical cluster")
    singular = np.linalg.svd(q_left.T @ q_right, compute_uv=False)
    if np.any(singular > 1.0 + 1e-12):
        raise ArithmeticError("principal-angle singular value exceeds 1 + 1e-12")
    return singular.tolist()


def exchange_physical(vector):
    vector = np.asarray(vector, dtype=float)
    n, n2, m = vector.shape
    if n != n2:
        raise ValueError("exchange requires square spatial axes")
    i = np.arange(n)[:, None]
    return vector[i, (-i - np.arange(n)[None, :]) % n, :][:, :, (-np.arange(m)) % m]


def exchange_correlation(vector):
    vector = np.asarray(vector, dtype=float)
    exchanged = exchange_physical(vector)
    return float(np.sum(vector * exchanged) / max(np.linalg.norm(vector) ** 2, 1e-300))


def reject_nonfinite(values):
    if not np.isfinite(np.asarray(values, dtype=float)).all():
        raise ValueError("nonfinite metric rejected")


def mode_metrics(positive, transverse, oversample, sectors, h, field, gain, mode):
    rate, eig_error, spectral = mode
    p5 = oversample.Padded(h, 5 * h.n, gain)
    p7 = oversample.Padded(h, 7 * h.n, gain)
    delta5 = transverse.spectral_to_physical(spectral)
    slope5 = positive.b.response(p5.lift(field), h.bias)[1]
    slope7 = positive.b.response(p7.lift(field), h.bias)[1]
    delta7 = centered_fourier_pad(delta5, 7 * h.n)
    retained7 = p7.project(delta7)
    analytic7 = p7.derivative(retained7, slope7)
    full7 = float(np.linalg.norm(analytic7 - rate * retained7) / np.linalg.norm(retained7))
    retained5 = p5.project(delta5)
    analytic5 = p5.derivative(retained5, slope5)
    full5 = float(np.linalg.norm(analytic5 - rate * retained5) / np.linalg.norm(retained5))
    reject_nonfinite((rate, eig_error, full5, full7))
    return {"rate": float(rate), "eigen_residual_5N": float(eig_error),
            "full_retained_jacobian_residual_5N": full5,
            "analytic_7N_projected_retained_residual": full7,
            "exchange_correlation": exchange_correlation(delta5),
            "vector": (delta5 / np.linalg.norm(delta5)).ravel().tolist()}


def evaluate_grid(field, n, gain, oversample, positive, sectors, transverse, markers):
    check_pause(markers)
    h = oversample.b.Hexagon("even", n, 48, kernel="finite", bias=.01)
    p5 = oversample.Padded(h, 5 * h.n, gain); p7 = oversample.Padded(h, 7 * h.n, gain)
    amps = h.waves.conj() @ field.ravel() / field.size
    product_phase = float(np.angle(np.prod(amps)))
    positive_phase = bool(np.prod(amps).real > 0 and abs(product_phase) < 1e-8)
    x_gt_y = bool(amps[0].real > amps[1].real)
    controls = {"5N": {"stationary": float(np.max(abs(p5.rhs(field)))), "independent": float(np.max(abs(oversample.independent_rhs(p5, field))))},
                "7N": {"stationary": float(np.max(abs(p7.rhs(field)))), "independent": float(np.max(abs(oversample.independent_rhs(p7, field))))}}
    block = positive.Even(sectors.Field(p5, field), (0., 0.))
    modes = block.modes(4)
    metrics = [mode_metrics(positive, transverse, oversample, sectors, h, field, gain, mode) for mode in modes]
    rates = [row["rate"] for row in metrics]
    return {"grid_n": n, "phase_check": {"x": float(amps[0].real), "y": float(amps[1].real), "z": float(amps[2].real),
                                              "product_phase": product_phase, "positive_phase": positive_phase, "x_gt_y": x_gt_y},
            "field_controls": controls,
            "modes": [{k: v for k, v in item.items() if k != "vector"} for item in metrics],
            "eigenvalue_gaps_adjacent": [float(rates[i] - rates[i + 1]) for i in range(3)],
            "accepted_controls": bool(positive_phase and x_gt_y and max(controls["5N"].values()) < 1e-12 and max(controls["7N"].values()) < 1e-12 and
                                      max(x["analytic_7N_projected_retained_residual"] for x in metrics) < FULL_RESIDUAL_TOL and
                                      max(x["full_retained_jacobian_residual_5N"] for x in metrics) < FULL_RESIDUAL_TOL and
                                      max(x["eigen_residual_5N"] for x in metrics) < MODE_RESIDUAL_TOL),
            "_vectors": [np.asarray(item["vector"]).reshape(n, n, 48) for item in metrics]}


def locate_n63(root, gain):
    name = f"positive-odd-n63-gain-{gain:.6f}.npy"
    path = root / "Figure38-123" / "positive_odd_quadrature" / name
    if not path.is_file():
        raise FileNotFoundError(name)
    return path


def run(args):
    markers = [Path(marker) for marker in args.pause_marker]
    if len(markers) < 2:
        raise ValueError("both Figure38-123/PAUSE and Figure38-124/PAUSE are required")
    check_pause(markers)
    sys.path.insert(0, str(Path(args.project_tools).resolve()))
    import bressloff_oversample as oversample
    import bressloff_positive_even as positive
    import bressloff_sectors as sectors
    import bressloff_transverse_arm as transverse
    root = Path(args.study_root); work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    status = Path(args.status); status.parent.mkdir(parents=True, exist_ok=True)
    rows, n63_rows = [], []
    for index, gain in enumerate(TARGET_GAINS, 1):
        check_pause(markers); status.write_text(f"pid={os.getpid()} phase=state index={index} gain={gain:.6f}\n", encoding="utf-8")
        source = root / FIELD_DIRECTORY / f"positive-odd-bandwidth-n81-gain-{gain:.6f}.npy"
        actual = sha256(source)
        if actual != EXPECTED[gain]: raise ValueError(f"input SHA256 mismatch for {source}")
        field = np.load(source, allow_pickle=False)
        if field.shape != (81, 81, 48) or not np.isfinite(field).all(): raise ValueError("N81 source shape/finiteness rejected")
        n81 = evaluate_grid(field, 81, gain, oversample, positive, sectors, transverse, markers)
        n81.update({"gain": gain, "source": {"path": f"{FIELD_DIRECTORY}/{source.name}", "sha256": actual}})
        rows.append(n81)
        source63 = locate_n63(root, gain); actual63 = sha256(source63)
        if actual63 != N63_EXPECTED[gain]: raise ValueError(f"N63 input SHA256 mismatch for {source63}")
        field63 = np.load(source63, allow_pickle=False)
        if field63.shape != (63, 63, 48) or not np.isfinite(field63).all(): raise ValueError("N63 source shape/finiteness rejected")
        n63 = evaluate_grid(field63, 63, gain, oversample, positive, sectors, transverse, markers)
        n63.update({"gain": gain, "source": {"path": f"Figure38-123/positive_odd_quadrature/{source63.name}", "sha256": actual63}})
        n63_rows.append(n63)
        status.write_text(f"pid={os.getpid()} phase=state-complete index={index} gain={gain:.6f}\n", encoding="utf-8")

    np.savez(work / "checkpoint-vectors.npz", **{f"n81_{r['gain']:.6f}": np.asarray(r["_vectors"]) for r in rows},
             **{f"n63_{r['gain']:.6f}": np.asarray(r["_vectors"]) for r in n63_rows})
    check_pause(markers)
    tracking, comparison = [], []
    for left, right in zip(rows, rows[1:]):
        assignment = all_four_assignments(left["_vectors"], right["_vectors"])
        tracking.append({"grid": "N81", "left_gain": left["gain"], "right_gain": right["gain"], **assignment,
                         "paired_subspace_singular_values": subspace_singular_values(left["_vectors"], right["_vectors"]),
                         "paired_exchange_correlations": [[left["modes"][i]["exchange_correlation"], right["modes"][j]["exchange_correlation"]] for i, j in enumerate(assignment["permutation"])]})
    for left, right in zip(n63_rows, n63_rows[1:]):
        assignment = all_four_assignments(left["_vectors"], right["_vectors"])
        tracking.append({"grid": "N63", "left_gain": left["gain"], "right_gain": right["gain"], **assignment,
                         "paired_subspace_singular_values": subspace_singular_values(left["_vectors"], right["_vectors"])})
    for fine, coarse in zip(rows, n63_rows):
        assignment = fourier_transfer_assignment(fine["_vectors"], coarse["_vectors"])
        drifts = []
        for i, j in enumerate(assignment["permutation"]):
            fine_rate, coarse_rate = fine["modes"][i]["rate"], coarse["modes"][j]["rate"]
            drifts.append({"n81_rank": i + 1, "n63_rank": j + 1, "n81_rate": fine_rate, "n63_rate": coarse_rate,
                           "relative_rate_drift": float(abs(coarse_rate - fine_rate) / max(abs(fine_rate), 1e-300)),
                           "below_0_1_percent": bool(abs(coarse_rate - fine_rate) / max(abs(fine_rate), 1e-300) < .001),
                           "exchange_sign_same": bool(np.sign(fine["modes"][i]["exchange_correlation"]) == np.sign(coarse["modes"][j]["exchange_correlation"]))})
        comparison.append({"gain": fine["gain"], **assignment, "rate_drifts": drifts})
    for group in (rows, n63_rows):
        for row in group:
            row.pop("_vectors")
    report = {"format": "bressloff-even-bandwidth-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
              "implementation_status": "bounded N81 four-mode inversion-even spatial-sensitivity diagnostic with N63 independent check",
              "public_claim_level": "finite-grid sampled evidence only; no exact symmetry, crossing, branch, or stability claim",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False,
              "false_claim_flags": {"finite_grid_only": True, "no_exact_symmetry_assumed": True, "no_exact_crossing_claim": True, "ambiguous_overlaps_are_flagged": True, "no_branch_proof": True},
              "grid": {"fine": {"n": 81, "m": 48}, "comparison": {"n": 63, "m": 48}, "shift": [0., 0.], "gains": list(TARGET_GAINS), "phase": "positive X>Y arm"},
              "method": "four leading inversion-even eigenpairs from 5N response; 7N independent analytic retained checks; N63 comparison matched by normalized centered-Fourier transfer; rank-2/rank-3 QR principal angles",
              "thresholds": {"stationary_residual": 1e-12, "analytic_7N_projected_retained_residual": FULL_RESIDUAL_TOL, "full_retained_jacobian_residual_5N": FULL_RESIDUAL_TOL, "mode_eigen_residual_5N": MODE_RESIDUAL_TOL, "overlap_confidence": .9, "assignment_margin": .02, "rate_drift_0_1_percent": .001},
              "states_N81": rows, "states_N63": n63_rows, "adjacent_tracking": tracking, "cross_grid_comparison": comparison,
              "finding": {"rate_drift": "See per-gain transfer-matched rate_drifts; each row reports whether drift is below 0.1% of the N81 rate magnitude.", "rank_changes": "Rank changes are reported as assignments only and are not equated with exact crossings.", "exchange_signs": "Exchange signs and support are retained per matched mode; ambiguous transfer or adjacent overlaps are explicitly flagged.", "support": "Each saved field passed the positive phase and X>Y checks. No stationary solve was performed."},
              "conclusion": "This is a finite three-gain N81 bandwidth sensitivity diagnostic with independent N63 checks. It reports transfer-matched rate drift, rank assignment, exchange sign, overlap ambiguity, and QR principal-angle diagnostics without a branch proof or exact-crossing claim.",
              "reproducible_cli": "python tools/bressloff_even_bandwidth.py --study-root . --project-tools tools --work-dir Figure38-124/even_bandwidth --status Figure38-124/even_bandwidth/status.txt --out reports/bressloff-even-bandwidth.json --pause-marker Figure38-123/PAUSE --pause-marker Figure38-124/PAUSE"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"pid={os.getpid()} phase=complete states={len(rows)}\n", encoding="utf-8")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--project-tools", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path, action="append", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
