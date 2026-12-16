"""Bounded midpoint spectrum test on the retained Figure38-117 N45 branch."""
import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigs

import bressloff_matched_extension as matched
import bressloff_orbit_bounds as orbit_bounds
import bressloff_secondary_modes as secondary
from bressloff_oversample import b

N, M = 45, 48
EXPECTED_SHAPE = (N, N, M)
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


def select_endpoint_indices(retained):
    if len(retained) < 2:
        raise ValueError("at least two retained fields are required")
    # The first/last bracket is the prescribed default; the caller can still
    # inspect the fourth/last alternative from the saved report.
    return 0, len(retained) - 1


def save_field_descriptor(path, field):
    value = np.asarray(field, dtype=np.float64)
    if value.shape != EXPECTED_SHAPE or not np.isfinite(value).all():
        raise ValueError("expected a finite N45,M48 field")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp.npy")
    np.save(temporary, value, allow_pickle=False)
    os.replace(temporary, path)
    return {"path": path.name, "shape": list(value.shape), "sha256": digest(path)}


def best_overlap_assignment(overlaps):
    matrix = np.asarray(overlaps, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("nonempty square overlap matrix required")
    rows, cols = linear_sum_assignment(-matrix)
    assignment = np.empty(matrix.shape[0], dtype=int)
    assignment[rows] = cols
    return assignment.tolist()


def euclidean_cosine_matrix(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("mode matrices must have matching vector dimensions")
    an = np.linalg.norm(a, axis=1)
    bn = np.linalg.norm(b, axis=1)
    if np.any(an <= 0) or np.any(bn <= 0):
        raise ValueError("zero eigenmode norm")
    return (a / an[:, None]) @ (b / bn[:, None]).T


def rank_switch_report(assignments):
    values = [list(map(int, row)) for row in assignments]
    switched = any(row[4] != 4 or row[5] != 5 for row in values)
    return {"tracked_base_ranks": [5, 6], "rank_5_or_6_switch_detected": switched,
            "assignments_by_state": values,
            "interpretation": "rank ordering changed for a tracked returned mode; this is not evidence of a crossing"}


def d6_distance(reverse_field, switched_field):
    return orbit_bounds.distances(np.asarray(reverse_field), np.asarray(switched_field))


def validate_field(path):
    field = np.load(path, allow_pickle=False)
    if field.shape != EXPECTED_SHAPE or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid N45,M48 field: {path}")
    return field


def validate_inputs(branch_report, branch_dir):
    retained = branch_report.get("retained", [])
    if len(retained) < 5:
        raise ValueError("branch report does not contain the five retained 1.17 fields")
    fields = []
    for item in retained:
        switched_entry, reverse_entry = item.get("switched", {}), item.get("reverse", {})
        switched_path, reverse_path = branch_dir / switched_entry["path"], branch_dir / reverse_entry["path"]
        if digest(switched_path) != switched_entry.get("sha256") or digest(reverse_path) != reverse_entry.get("sha256"):
            raise ValueError(f"retained field hash mismatch: {switched_path.name}")
        fields.append({"switched_path": switched_path, "switched": validate_field(switched_path),
                       "reverse_path": reverse_path, "reverse": validate_field(reverse_path),
                       "gain": float(item["gain"])})
    return fields


def physical_checks(h, field, gain):
    checks = {}
    for factor in (3, 5, 7):
        a = secondary.Padded(h, factor * h.n, gain)
        checks[str(factor)] = {
            "stationary_residual": float(np.max(np.abs(a.rhs(field)))),
            "independent_residual": float(np.max(np.abs(secondary.odd.independent_rhs(a, field)))),
        }
    return checks


def midpoint_correct(h, switched_left, switched_right, reverse_left, reverse_right, gain, work_dir, marker):
    midpoint = 0.5 * (switched_left + switched_right)
    reverse_midpoint = 0.5 * (reverse_left + reverse_right)
    switched = matched.fixed_gain_correct(h, midpoint, gain)
    check_pause(marker)
    reverse = matched.fixed_gain_correct(h, reverse_midpoint, gain)
    result = {"requested_gain": gain, "switched_status": switched["status"],
              "reverse_status": reverse["status"], "switched_checks": physical_checks(h, switched["field"], gain),
              "reverse_checks": physical_checks(h, reverse["field"], gain),
              "switched_iterations": switched["iterations"], "reverse_iterations": reverse["iterations"]}
    result["switched_field"] = save_field_descriptor(work_dir / "midpoint-switched.npy", switched["field"])
    result["reverse_field"] = save_field_descriptor(work_dir / "midpoint-reverse.npy", reverse["field"])
    result["d6_distance_bounds"] = None
    if switched["status"] == "converged" and reverse["status"] == "converged":
        result["d6_distance_bounds"] = d6_distance(reverse["field"], switched["field"])
    result["accepted"] = bool(
        switched["status"] == "converged" and reverse["status"] == "converged" and
        max(v["stationary_residual"] for k, v in result["switched_checks"].items() if k in ("5", "7")) <= PHYSICAL_TOL and
        max(v["independent_residual"] for k, v in result["switched_checks"].items() if k in ("5", "7")) <= PHYSICAL_TOL and
        max(v["stationary_residual"] for k, v in result["reverse_checks"].items() if k in ("5", "7")) <= PHYSICAL_TOL and
        max(v["independent_residual"] for k, v in result["reverse_checks"].items() if k in ("5", "7")) <= PHYSICAL_TOL)
    return result


def spectrum_rows(h, field, gain, factor):
    a, slope, metric, jac = secondary.metric_data(h, field, factor, gain)
    seed_material = hashlib.sha256(np.asarray(field, dtype=np.float64).tobytes() + str(factor).encode()).digest()
    seed = np.random.default_rng(int.from_bytes(seed_material[:8], "little", signed=False)).standard_normal(field.size)
    values, vectors = eigs(LinearOperator((field.size, field.size), matvec=jac, dtype=float),
                            k=8, which="LR", ncv=20, tol=3e-8, maxiter=360, v0=seed,
                            return_eigenvectors=True)
    order = np.argsort(values.real)[::-1]
    q = secondary.translations_metric(field, metric)
    modes, rows = [], []
    for index in order:
        value = values[index]
        vector = np.real_if_close(vectors[:, index], tol=1000)
        if np.iscomplexobj(vector):
            raise ValueError("materially complex eigenmode")
        vector = secondary.normalized_metric(np.asarray(vector, dtype=float), metric)
        residual = jac(vector) - float(value.real) * vector
        translation_subspace_overlap_squared = float(sum((q[:, j] @ metric(vector)) ** 2 for j in range(2)))
        modes.append(vector)
        rows.append({"rank_by_real_part": len(rows) + 1, "rate": float(value.real),
                     "imaginary_part": float(value.imag),
                     "translation_subspace_overlap_squared": translation_subspace_overlap_squared,
                     "slope_metric_residual": float(np.sqrt(max(0.0, residual @ metric(residual)))),
                     "unprojected_jacobian_residual_l2": float(np.linalg.norm(residual))})
    nontranslation = [row for row in rows if row["translation_subspace_overlap_squared"] < 1e-8]
    if not nontranslation:
        raise ValueError("no resolved nontranslation mode")
    return {"response_grid": factor * h.n, "returned_modes": rows,
            "largest_real_mode": rows[0], "closest_to_zero_nontranslation": min(nontranslation, key=lambda row: abs(row["rate"])),
            "nontranslation_threshold_squared": 1e-8,
            "translation_basis_treated_as_subspace": True, "_vectors": modes}


def track_modes(h, states, marker, status):
    spectra = {}
    for label, field, gain in states:
        check_pause(marker)
        status.write_text(f"pid={os.getpid()} phase=spectrum state={label} factor=3 iterations=1 results=running\n", encoding="utf-8")
        three = spectrum_rows(h, field, gain, 3)
        status.write_text(f"pid={os.getpid()} phase=spectrum state={label} factor=5 iterations=2 results=running\n", encoding="utf-8")
        five = spectrum_rows(h, field, gain, 5)
        spectra[label] = {"gain": gain, "spectrum_3n": three, "spectrum_5n": five}
    base = spectra[states[0][0]]["spectrum_5n"]
    base_vectors = list(base["_vectors"])
    for label, entry in spectra.items():
        entry_vectors = list(entry["spectrum_5n"]["_vectors"])
        overlaps = euclidean_cosine_matrix(np.asarray(base_vectors), np.asarray(entry_vectors))
        assignment = best_overlap_assignment(np.abs(overlaps))
        entry["mode_overlap_to_first_endpoint_5n_euclidean_cosine"] = np.abs(overlaps).tolist()
        entry["tracked_mode_assignment"] = assignment
    rank_report = rank_switch_report([entry["tracked_mode_assignment"] for entry in spectra.values()])
    for entry in spectra.values():
        for key in ("spectrum_3n", "spectrum_5n"):
            entry[key].pop("_vectors", None)
    return spectra, rank_report


def run(branch_report_path, branch_dir, out, work_dir, status, marker):
    check_pause(marker)
    baseline = Path(__file__).resolve().parents[1] / "reports" / "bressloff-branch-crossing.json"
    previous_report = json.loads(baseline.read_bytes()) if baseline.exists() else None
    report = json.loads(Path(branch_report_path).read_text(encoding="utf-8"))
    fields = validate_inputs(report, branch_dir)
    left_index, right_index = select_endpoint_indices(report["retained"])
    left_path, left, left_gain = fields[left_index]["switched_path"], fields[left_index]["switched"], fields[left_index]["gain"]
    right_path, right, right_gain = fields[right_index]["switched_path"], fields[right_index]["switched"], fields[right_index]["gain"]
    h = b.Hexagon("even", N, M)
    gain = 0.5 * (left_gain + right_gain)
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(f"pid={os.getpid()} phase=midpoint correction iterations=0 results=running\n", encoding="utf-8")
    midpoint = midpoint_correct(h, left, right, fields[left_index]["reverse"], fields[right_index]["reverse"], gain, work_dir, marker)
    states = [("endpoint_first", left, left_gain), ("midpoint", np.load(work_dir / "midpoint-switched.npy", allow_pickle=False), gain),
              ("endpoint_last", right, right_gain)]
    spectra, rank_report = track_modes(h, states, marker, status)
    replay = {"previous_report_present": previous_report is not None,
              "midpoint_arrays_match_previous": False, "eigenvalues_match_previous": False}
    if previous_report is not None:
        old_mid = previous_report.get("midpoint", {}).get("field_hash_descriptors", {})
        replay["midpoint_arrays_match_previous"] = all(
            old_mid.get(side, {}).get("sha256") == midpoint[f"{side}_field"]["sha256"]
            for side in ("switched", "reverse"))
        old_states = {row.get("label"): row for row in previous_report.get("states", [])}
        checks = []
        for label, entry in spectra.items():
            old = old_states.get(label, {}).get("spectrum", {}).get("spectrum_5n", {}).get("returned_modes", [])
            new = entry["spectrum_5n"]["returned_modes"]
            checks.append(len(old) == len(new) and np.allclose([x["rate"] for x in old], [x["rate"] for x in new], rtol=0, atol=2e-10))
        replay["eigenvalues_match_previous"] = bool(checks) and all(checks)
    result = {
        "format": "bressloff-branch-crossing-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "implementation_status": "bounded deterministic midpoint one-cell spectrum diagnostic with Euclidean-cosine bijective tracking and independent 5N checks",
        "public_claim_level": "finite-grid candidate diagnostic; no crossing, completeness, or global connection claim",
        "retained_grid": N, "orientations": M, "bias": 0.01,
        "endpoint_selection": {"indices": [left_index, right_index], "policy": "first and last retained fields",
                               "first": {"path": f"Figure38-117/branch_tangents/{left_path.name}", "gain": left_gain, "sha256": digest(left_path)},
                               "last": {"path": f"Figure38-117/branch_tangents/{right_path.name}", "gain": right_gain, "sha256": digest(right_path)}},
        "midpoint": {"gain": gain, "correction": midpoint, "field_hash_descriptors": {
            "switched": midpoint["switched_field"], "reverse": midpoint["reverse_field"]}},
        "states": [{"label": label, "gain": g, "spectrum": spectra[label]} for label, _field, g in states],
        "rank_tracking": rank_report,
        "replay": replay,
        "translation_policy": "the two translation derivatives are treated as one slope-metric translation subspace; individual translation identities are not inferred",
        "acceptance_policy": "5N corrector and independent 7N residuals accept the midpoint; 3N residuals remain an underresolved fixed-field diagnostic",
        "limits": ["Only the saved N45,M48 switched fields from Figure38-117/branch_tangents are inputs; midpoint fields are generated averages corrected independently at equal gain.",
                   "5N modes use absolute normalized Euclidean cosines and a linear-sum bijection; rank-5/rank-6 switches are reported without a crossing claim.",
                   "3N is underresolved at these fixed fields and is not an acceptance grid; the most weakly damped nontranslation mode is not a completeness claim.",
                   "No crossing, continuous branch connection, global connection, or no-crossing claim is made."],
        "source_provenance": {"branch_report": "reports/bressloff-branch-tangents.json", "branch_report_sha256_lf": hashlib.sha256(Path(branch_report_path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()},
        "reproducible_cli": "python tools/bressloff_branch_crossing.py --branch-zip Figure38-117.zip --branch-report reports/bressloff-branch-tangents.json --out replay/branch-crossing.json --work-dir replay/branch_crossing --status replay/branch_crossing/status.txt",
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"pid={os.getpid()} phase=complete iterations=3 results=accepted={midpoint['accepted']}\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch-dir", type=Path)
    parser.add_argument("--branch-zip", type=Path)
    parser.add_argument("--branch-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path)
    args = parser.parse_args()
    marker = args.pause_marker or (Path(os.environ["BRESSLOFF_PAUSE_MARKER"]) if os.getenv("BRESSLOFF_PAUSE_MARKER") else None)
    check_pause(marker)
    if bool(args.branch_dir) == bool(args.branch_zip):
        raise ValueError("choose exactly one of --branch-dir or --branch-zip")
    if args.branch_zip:
        with tempfile.TemporaryDirectory(prefix="bressloff-branch-crossing-") as temp:
            with zipfile.ZipFile(args.branch_zip) as archive:
                names = [name for name in archive.namelist() if name.startswith("branch_tangents/") and name.endswith(".npy")]
                archive.extractall(temp, names)
            run(args.branch_report, Path(temp) / "branch_tangents", args.out, args.work_dir, args.status, marker)
    else:
        run(args.branch_report, args.branch_dir, args.out, args.work_dir, args.status, marker)


if __name__ == "__main__":
    main()
