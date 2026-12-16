"""Bounded 5N rank-5/6 eigenpair rotation continuation from the 1.19 midpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs

import bressloff_matched_extension as matched
import bressloff_branch_crossing as branch_helpers
import bressloff_secondary_modes as secondary
from bressloff_oversample import b

N, M = 45, 48
START_GAIN = 0.16593051289743665
DEFAULT_EXCESSES = (0.0007, 0.0014, 0.0028, 0.0050)
RATE_ZERO_TOL = 1.0e-6
PHYSICAL_TOL = 1.5e-12


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_pause(marker):
    if marker and Path(marker).exists():
        raise RuntimeError(f"pause marker present: {marker}")


def target_gains(start, excesses):
    return [float(start + excess) for excess in excesses]


def euclidean_cosines(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or np.any(an <= 0) or np.any(bn <= 0):
        raise ValueError("nonzero mode matrices with matching vector dimensions required")
    return np.abs(branch_helpers.euclidean_cosine_matrix(a, b))


def subspace_principal_angles(left, right):
    q_left, _ = np.linalg.qr(np.asarray(left, dtype=float).T)
    q_right, _ = np.linalg.qr(np.asarray(right, dtype=float).T)
    cosines = np.linalg.svd(q_left[:, :left.shape[0]].T @ q_right[:, :right.shape[0]], compute_uv=False)
    cosines = np.clip(np.sort(cosines)[::-1], 0.0, 1.0)
    return {"dimension": int(len(cosines)), "cosines": cosines.tolist(),
            "angles_radians": np.arccos(cosines).tolist()}


def zero_rate_interpretation(rates, gaps):
    if any(abs(float(rate)) <= RATE_ZERO_TOL for rate in rates):
        return "sampled_near_zero_rate"
    return "no_zero_rate_evidence"


def validate_field(path, expected_hash=None):
    field = np.load(path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid N45,M48 field: {path}")
    actual = digest(path)
    if expected_hash is not None and actual != expected_hash:
        raise ValueError(f"field hash mismatch: {path}")
    return field


def spectrum_5n(h, field, gain, status, label, marker):
    check_pause(marker)
    status.write_text(f"pid={os.getpid()} phase=5N-spectrum state={label} iterations=1 results=running\n", encoding="utf-8")
    _a, _slope, metric, jac = secondary.metric_data(h, field, 5, gain)
    seed_material = hashlib.sha256(np.asarray(field, dtype=np.float64).tobytes() + repr(float(gain)).encode()).digest()
    seed = np.random.default_rng(int.from_bytes(seed_material[:8], "little")).standard_normal(field.size)
    values, vectors = eigs(LinearOperator((field.size, field.size), matvec=jac, dtype=float),
                            k=8, which="LR", ncv=20, tol=3e-8, maxiter=360, v0=seed,
                            return_eigenvectors=True)
    order = np.argsort(values.real)[::-1]
    q = secondary.translations_metric(field, metric)
    modes, rows = [], []
    for rank, index in enumerate(order, 1):
        value = values[index]
        vector = np.real_if_close(vectors[:, index], tol=1000)
        if np.iscomplexobj(vector):
            raise ValueError("materially complex eigenmode")
        vector = secondary.normalized_metric(np.asarray(vector, dtype=float), metric)
        residual = jac(vector) - float(value.real) * vector
        translation_overlap = float(sum((q[:, j] @ metric(vector)) ** 2 for j in range(2)))
        modes.append(vector)
        rows.append({"rank_by_real_part": rank, "rate": float(value.real), "imaginary_part": float(value.imag),
                     "translation_subspace_overlap_squared": translation_overlap,
                     "slope_metric_residual": float(np.sqrt(max(0.0, residual @ metric(residual)))),
                     "unprojected_jacobian_residual_l2": float(np.linalg.norm(residual))})
    return {"response_grid": 5 * N, "returned_modes": rows,
            "closest_to_zero_nontranslation": min((row for row in rows if row["translation_subspace_overlap_squared"] < 1e-8),
                                                   key=lambda row: abs(row["rate"])),
            "nontranslation_threshold_squared": 1e-8, "translation_basis_treated_as_subspace": True}, modes


def mode_comparison(previous, current):
    old_modes, new_modes = previous["modes"], current["modes"]
    matrix = euclidean_cosines(old_modes, new_modes)
    midpoint_matrix = euclidean_cosines(current["midpoint_modes"], new_modes)
    ranks = [4, 5]
    old_rates = [previous["spectrum"]["returned_modes"][r]["rate"] for r in ranks]
    new_rates = [current["spectrum"]["returned_modes"][r]["rate"] for r in ranks]
    gap = abs(new_rates[0] - new_rates[1])
    return {"tracked_ranks": [5, 6], "incremental_absolute_euclidean_cosines": matrix[np.ix_(ranks, ranks)].tolist(),
            "midpoint_absolute_euclidean_cosines": midpoint_matrix[np.ix_(ranks, ranks)].tolist(),
            "subspace_principal_angles": subspace_principal_angles(np.asarray(current["midpoint_modes"])[ranks], np.asarray(new_modes)[ranks]),
            "rates": new_rates, "absolute_rate_gap": float(gap),
            "rate_order": "rank_5_above_rank_6" if new_rates[0] >= new_rates[1] else "rank_6_above_rank_5",
            "zero_rate_check": zero_rate_interpretation(new_rates, [gap])}


def run(midpoint_path, branch_report_path, out, work_dir, status, marker, excesses):
    check_pause(marker)
    branch = json.loads(Path(branch_report_path).read_text(encoding="utf-8"))
    if float(branch["midpoint"]["gain"]) != START_GAIN:
        raise ValueError("branch report midpoint gain is not the prescribed 1.19 start")
    descriptor = branch["midpoint"]["field_hash_descriptors"]["switched"]
    midpoint = validate_field(midpoint_path, descriptor["sha256"])
    work_dir.mkdir(parents=True, exist_ok=True)
    h = b.Hexagon("even", N, M)
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(f"pid={os.getpid()} phase=midpoint-5N iterations=0 results=running\n", encoding="utf-8")
    midpoint_spectrum, midpoint_modes = spectrum_5n(h, midpoint, START_GAIN, status, "midpoint", marker)
    stored_midpoint = next(row for row in branch["states"] if row["label"] == "midpoint")["spectrum"]["spectrum_5n"]
    recomputed_rates = [row["rate"] for row in midpoint_spectrum["returned_modes"]]
    stored_rates = [row["rate"] for row in stored_midpoint["returned_modes"]]
    midpoint_rate_check = bool(np.allclose(recomputed_rates, stored_rates, rtol=0, atol=2e-8))
    if not midpoint_rate_check:
        raise ValueError("recomputed midpoint 5N rates disagree with stored rates")
    fields = [{"label": "midpoint", "gain": START_GAIN, "field": midpoint, "spectrum": midpoint_spectrum, "modes": midpoint_modes}]
    previous = fields[0]
    rows = []
    for index, gain in enumerate(target_gains(START_GAIN, excesses), 1):
        check_pause(marker)
        status.write_text(f"pid={os.getpid()} phase=corrector state=excess-{excesses[index-1]:.4f} iterations={index} results=running\n", encoding="utf-8")
        corrected = matched.fixed_gain_correct(h, previous["field"], gain)
        if corrected["status"] != "converged" or max(corrected["checks"]["residual_5n_corrector"], corrected["checks"]["residual_7n_independent"]) > PHYSICAL_TOL:
            raise RuntimeError(f"5N/7N acceptance failed at gain {gain}")
        field_path = work_dir / f"field-excess-{excesses[index-1]:.4f}.npy"
        np.save(field_path, corrected["field"], allow_pickle=False)
        spectrum, modes = spectrum_5n(h, corrected["field"], gain, status, f"excess-{excesses[index-1]:.4f}", marker)
        current = {"gain": gain, "field": corrected["field"], "spectrum": spectrum, "modes": modes, "midpoint_modes": midpoint_modes}
        comparison = mode_comparison(previous, current)
        rows.append({"label": f"excess_{excesses[index-1]:.4f}", "excess": excesses[index-1], "gain": gain,
                     "field": {"path": field_path.name, "shape": list(corrected["field"].shape), "sha256": digest(field_path)},
                     "correction": {k: v for k, v in corrected.items() if k != "field"}, "spectrum_5n": spectrum,
                     "comparison": comparison})
        previous = current
    result = {"format": "bressloff-pair-rotation-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
              "implementation_status": "bounded N45 M48 fixed-gain continuation with 5N eigenspectra and 7N independent acceptance",
              "public_claim_level": "finite-grid rotation diagnostic; no crossing or unsampled-interval claim", "retained_grid": N, "orientations": M, "bias": 0.01,
              "start": {"gain": START_GAIN, "field": {"path": "Figure38-119/branch_crossing/midpoint-switched.npy", "shape": list(midpoint.shape), "sha256": digest(midpoint_path)},
                        "midpoint_5n_recomputed_rate_match": midpoint_rate_check, "midpoint_5n_spectrum": midpoint_spectrum},
              "target_excesses": list(excesses), "states": rows,
              "zero_rate_assessment": "The sampled rank-5/rank-6 rates remain finite-grid quantities; report zero_rate_check per point. No zero-rate event is inferred unless a sampled rate is within the stated tolerance.",
              "limits": ["Only midpoint and four forward gains are sampled; no claim is made across unsampled intervals.", "5N is the spectrum grid; 5N corrector and independent 7N residuals are acceptance checks.", "Individual rank labels can exchange under overlap tracking; the two-dimensional span angles are the invariant rotation diagnostic.", "No 3N solve is performed by this continuation."],
              "source_provenance": {"branch_report": "reports/bressloff-branch-crossing.json", "branch_report_sha256_lf": hashlib.sha256(Path(branch_report_path).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "midpoint_source": "Figure38-119/branch_crossing/midpoint-switched.npy"},
              "reproducible_cli": "python tools/bressloff_pair_rotation.py --midpoint Figure38-119/branch_crossing/midpoint-switched.npy --branch-report reports/bressloff-branch-crossing.json --out replay/pair-rotation.json --work-dir replay/pair_rotation --status replay/pair_rotation/status.txt --pause-marker Figure38-119/PAUSE"}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"pid={os.getpid()} phase=complete iterations={len(rows)} results=accepted\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--midpoint", type=Path, required=True)
    parser.add_argument("--branch-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path, default=None)
    parser.add_argument("--excess", type=float, action="append", dest="excesses")
    args = parser.parse_args()
    marker = args.pause_marker or (Path(os.environ["BRESSLOFF_PAUSE_MARKER"]) if os.getenv("BRESSLOFF_PAUSE_MARKER") else None)
    run(args.midpoint, args.branch_report, args.out, args.work_dir, args.status, marker,
        tuple(args.excesses) if args.excesses else DEFAULT_EXCESSES)


if __name__ == "__main__":
    main()
