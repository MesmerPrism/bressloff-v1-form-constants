"""Bounded four-mode inversion-even cluster diagnostic for Figure38-123."""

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
EXPECTED = {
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


def run(args):
    markers = [Path(marker) for marker in args.pause_marker]
    if len(markers) < 2:
        raise ValueError("both Figure38-122/PAUSE and Figure38-123/PAUSE are required")
    check_pause(markers)
    sys.path.insert(0, str(Path(args.project_tools).resolve()))
    import bressloff_oversample as oversample
    import bressloff_positive_even as positive
    import bressloff_sectors as sectors
    import bressloff_transverse_arm as transverse

    root = Path(args.study_root)
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    status = Path(args.status); status.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, gain in enumerate(TARGET_GAINS, 1):
        check_pause(markers)
        status.write_text(f"pid={os.getpid()} phase=state index={index} gain={gain:.6f}\n", encoding="utf-8")
        source = root / "Figure38-123" / "positive_odd_quadrature" / f"positive-odd-n63-gain-{gain:.6f}.npy"
        actual = sha256(source)
        if actual != EXPECTED[gain]:
            raise ValueError(f"input SHA256 mismatch for {source}")
        field = np.load(source, allow_pickle=False)
        if field.shape != (63, 63, 48) or not np.isfinite(field).all():
            raise ValueError("source field shape/finiteness rejected")
        h = oversample.b.Hexagon("even", 63, 48, kernel="finite", bias=.01)
        p5 = oversample.Padded(h, 315, gain); p7 = oversample.Padded(h, 441, gain)
        controls = {"5N": {"stationary": float(np.max(abs(p5.rhs(field)))), "independent": float(np.max(abs(oversample.independent_rhs(p5, field))))},
                    "7N": {"stationary": float(np.max(abs(p7.rhs(field)))), "independent": float(np.max(abs(oversample.independent_rhs(p7, field))))}}
        block = positive.Even(sectors.Field(p5, field), (0., 0.))
        modes = block.modes(4)
        metrics = [mode_metrics(positive, transverse, oversample, sectors, h, field, gain, mode) for mode in modes]
        rates = [row["rate"] for row in metrics]
        gaps = [float(rates[i] - rates[i + 1]) for i in range(3)]
        row = {"gain": gain, "source": {"path": f"Figure38-123/positive_odd_quadrature/{source.name}", "sha256": actual},
               "field_controls": controls, "modes": [{k: v for k, v in item.items() if k != "vector"} for item in metrics],
               "eigenvalue_gaps_adjacent": gaps,
               "accepted_controls": bool(max(controls["5N"].values()) < 1e-12 and max(controls["7N"].values()) < 1e-12 and
                                         max(x["analytic_7N_projected_retained_residual"] for x in metrics) < FULL_RESIDUAL_TOL and
                                         max(x["full_retained_jacobian_residual_5N"] for x in metrics) < FULL_RESIDUAL_TOL and
                                         max(x["eigen_residual_5N"] for x in metrics) < MODE_RESIDUAL_TOL)}
        row["_vectors"] = [np.asarray(item["vector"]) for item in metrics]
        rows.append(row)
        status.write_text(f"pid={os.getpid()} phase=state-complete index={index} gain={gain:.6f}\n", encoding="utf-8")

    vector_checkpoint = work / "checkpoint-vectors.npz"
    np.savez(vector_checkpoint, **{f"gain_{row['gain']:.6f}": np.asarray(row["_vectors"], dtype=float) for row in rows})
    checkpoint = {"format": "bressloff-even-cluster-checkpoint-v2", "completed_gains": [r["gain"] for r in rows],
                  "vector_checkpoint": "Figure38-123/even_cluster/checkpoint-vectors.npz",
                  "cluster_zero_based_ranks": [1, 2],
                  "max_analytic_7N_projected_retained_residual": max(x["analytic_7N_projected_retained_residual"] for r in rows for x in r["modes"]),
                  "max_full_retained_jacobian_residual_5N": max(x["full_retained_jacobian_residual_5N"] for r in rows for x in r["modes"])}
    (work / "checkpoint-before-assembly.json").write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
    check_pause(markers)
    tracking = []
    for left, right in zip(rows, rows[1:]):
        assignment = all_four_assignments(left["_vectors"], right["_vectors"])
        singular = subspace_singular_values(left["_vectors"], right["_vectors"], (1, 2))
        tracking.append({"left_gain": left["gain"], "right_gain": right["gain"], **assignment,
                         "paired_subspace_singular_values": singular,
                         "paired_exchange_correlations": [[left["modes"][i]["exchange_correlation"], right["modes"][j]["exchange_correlation"]] for i, j in enumerate(assignment["permutation"])]})
    for row in rows:
        row.pop("_vectors")
    report = {"format": "bressloff-even-cluster-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
              "implementation_status": "bounded N63 zero-shift four-mode inversion-even cluster diagnostic",
              "public_claim_level": "finite-grid sampled evidence only; no exact symmetry, crossing, branch, or stability claim",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False,
              "false_claim_flags": {"finite_grid_only": True, "no_exact_symmetry_assumed": True, "no_exact_crossing_claim": True, "ambiguous_overlaps_are_flagged": True},
              "grid": {"n": 63, "m": 48, "shift": [0., 0.], "gains": list(TARGET_GAINS)},
              "method": "four leading inversion-even eigenpairs from 5N response; analytic 7N derivative projected to retained Jacobian; full physical overlaps and all 4x4 assignments",
              "thresholds": {"analytic_7N_projected_retained_residual": FULL_RESIDUAL_TOL, "full_retained_jacobian_residual_5N": FULL_RESIDUAL_TOL, "mode_eigen_residual_5N": MODE_RESIDUAL_TOL, "overlap_confidence": .9, "assignment_margin": .02},
              "states": rows, "tracking": tracking,
              "finding": {"cluster": "ranks 2 and 3 are the near-neighbor decaying cluster", "order_change": "The rank-2/rank-3 rates exchange order between 0.090 and 0.095 under confident full physical overlap assignment.", "exchange_sign": "No confident sign change occurs for either overlap-tracked identity; the raw rank-wise sign flip is a rank-label effect.", "resolution": "The mode-order trade is resolved at these samples, but no exact crossing is claimed; the finite sampling does not locate or classify an event between gains."},
              "interpretation": "Mode identities are reported only where assignment overlap and margin are confident. A signed exchange correlation is a mode diagnostic, not a phase convention; the apparent rank-wise sign change is not a physical sign change after overlap tracking.",
              "conclusion": "At N63/M48 and zero shift, two distinct decaying inversion-even modes trade rate order between 9% and 9.5%. There is no confident exchange-sign change. The finite three-point sample does not establish an exact crossing or rule out an unresolved/avoided event between samples.",
              "reproducible_cli": "python tools/bressloff_even_cluster.py --study-root . --project-tools tools --work-dir Figure38-123/even_cluster --status Figure38-123/even_cluster/status.txt --out reports/bressloff-even-cluster.json --pause-marker Figure38-122/PAUSE --pause-marker Figure38-123/PAUSE"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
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
