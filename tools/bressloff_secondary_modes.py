"""Bounded secondary-mode diagnostics on the saved N45 switched branch."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs

import bressloff_odd_switch as odd
from bressloff_oversample import Padded, b
from bressloff_switched_modes import metric_data, normalized_metric, translations_metric


N45_FACTORS = (3, 5, 7)
PAUSE_ENV = "BRESSLOFF_PAUSE_MARKER"
EXPECTED_RESUME_HASHES = {
    "Figure38-115/switched-45-10.npy": "1fb7d50afa49e7fddb7dff070a6b4784e20e3151b32ed6b9427bd7f1e3a01a8e",
    "Figure38-116/switched_forward/switched-forward-step-026.npy": "a0884da4ba84eb2f5ae40eeeffa15b5c8699043430d768df6bc74ea4dd34f35a",
    "Figure38-116/switched_forward/switched-forward-endpoint.npy": "845f2c7c0e227561719443f35e2b0785724075ac2e9655cee4d94ee00ea4a1c8",
}
APPROVED_STATES = (
    ("baseline_10_percent", 0.1, "Figure38-115/switched-45-10.npy", "reports/bressloff-switched-modes.json"),
    ("switched_step_26", 0.13095806265538582, "Figure38-116/switched_forward/switched-forward-step-026.npy", "reports/bressloff-matched-forward.json"),
    ("switched_step_46", 0.15094055768557818, "Figure38-116/switched_forward/switched-forward-endpoint.npy", "reports/bressloff-switched-forward.json"),
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_pause(marker):
    if marker and marker.exists():
        raise RuntimeError(f"pause marker present: {marker}")


def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid report: {path}") from exc


def validate_resume_state(row, path, h):
    portable = row["field"]["path"]
    if portable not in EXPECTED_RESUME_HASHES:
        raise ValueError(f"resume field is not an approved 1.15/1.16 input: {portable}")
    actual_hash = digest(path)
    if actual_hash != row["field"]["sha256"] or actual_hash != EXPECTED_RESUME_HASHES[portable]:
        raise ValueError(f"resume hash mismatch: {portable}")
    field = np.load(path, allow_pickle=False)
    if tuple(field.shape) != tuple(row["field"]["shape"]) or not np.isfinite(field).all():
        raise ValueError(f"invalid resume field: {portable}")
    guards = physical_guards(h, field, float(row["gain"]))
    expected = row["physical_guards"]
    for factor, values in guards.items():
        for key, value in values.items():
            if not np.isclose(value, expected[factor][key], rtol=2e-8, atol=2e-14):
                raise ValueError(f"resume guard mismatch: {portable} {factor} {key}")
    result = dict(row)
    result["resume_validation"] = {"sha256": actual_hash, "physical_guards_recomputed": guards}
    return result


def final_branch_state(branch_report, branch_dir):
    retained = branch_report.get("retained", [])
    rows = {int(row["step"]): row for row in branch_report.get("rows", [])
            if "step" in row and row.get("switched_status") == "converged"}
    if not retained:
        raise ValueError("branch-tangents report has no retained state")
    item = max(retained, key=lambda value: float(value["gain"]))
    step = int(Path(item["switched"]["path"]).stem.split("-")[-1])
    row = rows.get(step)
    if row is None:
        raise ValueError("branch-tangents retained state lacks an accepted row")
    if float(row["attained_gain"]) != float(item["gain"]):
        raise ValueError("branch-tangents final row gain does not match retained gain")
    if branch_report.get("input_hashes", {}).get("switched_step_46") != EXPECTED_RESUME_HASHES[APPROVED_STATES[2][2]]:
        raise ValueError("branch-tangents step-46 provenance hash mismatch")
    path = branch_dir / item["switched"]["path"]
    if digest(path) != item["switched"]["sha256"]:
        raise ValueError("branch-tangents final field hash mismatch")
    return path, float(item["gain"]), f"branch_tangents_step_{step:03d}", step


def from_scratch_states(input_root, data_dir, marker):
    h = b.Hexagon("even", 45, 48)
    states = []
    for label, gain, portable, _source_report in APPROVED_STATES:
        path = input_root / Path(portable)
        if digest(path) != EXPECTED_RESUME_HASHES[portable]:
            raise ValueError(f"approved source hash mismatch: {portable}")
        states.append(analyze_state(path, gain, label, data_dir, marker, Path(portable)))
    return states


def physical_guards(h, field, gain):
    out = {}
    for factor in N45_FACTORS:
        a = Padded(h, factor * h.n, gain)
        out[str(factor)] = {
            "stationary_residual": float(np.max(np.abs(a.rhs(field)))),
            "independent_residual": float(np.max(np.abs(odd.independent_rhs(a, field)))),
        }
    a7 = Padded(h, 7 * h.n, gain)
    out["7"] = {
        "stationary_residual": float(np.max(np.abs(a7.rhs(field)))),
        "independent_residual": float(np.max(np.abs(odd.independent_rhs(a7, field)))),
    }
    if not all(np.isfinite(v) for row in out.values() for v in row.values()):
        raise ValueError("nonfinite physical guard")
    return out


def spectrum(h, field, gain, factor, k=8):
    a, slope, metric, jac = metric_data(h, field, factor, gain)
    n = field.size
    op = LinearOperator((n, n), matvec=jac, dtype=float)
    values, vectors = eigs(op, k=k, which="LR", ncv=max(2 * k + 4, 20),
                           tol=3e-8, maxiter=360, return_eigenvectors=True)
    order = np.argsort(values.real)[::-1]
    values, vectors = values[order], vectors[:, order]
    q = translations_metric(field, metric)
    rows = []
    for index, value in enumerate(values):
        vector = np.real_if_close(vectors[:, index], tol=1000)
        if np.iscomplexobj(vector):
            raise ValueError("materially complex eigenmode")
        vector = normalized_metric(np.asarray(vector, dtype=float), metric)
        residual = jac(vector) - float(value.real) * vector
        overlap = [float(abs(q[:, j] @ metric(vector))) for j in range(2)]
        rows.append({
            "rank_by_real_part": index + 1,
            "rate": float(value.real),
            "imaginary_part": float(value.imag),
            "translation_overlaps": overlap,
            "translation_overlap_squared": float(sum(x * x for x in overlap)),
            "slope_metric_residual": float(np.sqrt(max(0.0, residual @ metric(residual)))),
            "unprojected_jacobian_residual_l2": float(np.linalg.norm(residual)),
            "unprojected_jacobian_residual_max": float(np.max(np.abs(residual))),
        })
    nontranslation = [row for row in rows if row["translation_overlap_squared"] < 1e-8]
    if not nontranslation:
        raise ValueError("no resolved nontranslation mode in returned spectrum")
    closest = min(nontranslation, key=lambda row: abs(row["rate"]))
    return {
        "response_grid": factor * h.n,
        "returned_modes": rows,
        "largest_real_mode": rows[0],
        "closest_to_zero_nontranslation": closest,
        "nontranslation_threshold_squared": 1e-8,
    }


def analyze_state(path, gain, label, data_dir, marker, report_path=None):
    check_pause(marker)
    try:
        field = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid field: {path}") from exc
    if field.shape != (45, 45, 48) or not np.isfinite(field).all():
        raise ValueError(f"invalid field: {path}")
    h = b.Hexagon("even", 45, 48)
    row = {"label": label, "gain": gain, "field": {
        "path": (report_path or path).as_posix(), "sha256": digest(path), "shape": list(field.shape)},
        "physical_guards": physical_guards(h, field, gain)}
    data_dir.joinpath("status.txt").write_text(
        f"pid={os.getpid()} state={label} phase=3N\n", encoding="utf-8")
    row["spectrum_3n"] = spectrum(h, field, gain, 3)
    data_dir.joinpath("status.txt").write_text(
        f"pid={os.getpid()} state={label} phase=5N\n", encoding="utf-8")
    row["spectrum_5n"] = spectrum(h, field, gain, 5)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-report", type=Path, default=None)
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--branch-report", type=Path, default=Path("reports/bressloff-branch-tangents.json"))
    parser.add_argument("--branch-dir", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path, default=None)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    marker = args.pause_marker or (Path(os.environ[PAUSE_ENV]) if os.getenv(PAUSE_ENV) else None)
    check_pause(marker)
    args.data_dir.joinpath("status.txt").write_text(f"started pid={os.getpid()}\n", encoding="utf-8")
    if args.resume_report is not None and args.from_scratch:
        raise ValueError("choose --resume-report or --from-scratch, not both")
    if args.resume_report is None or args.from_scratch:
        states = from_scratch_states(args.input_root, args.data_dir, marker)
    else:
        resume = load_json(args.resume_report)
        if resume.get("format") != "bressloff-secondary-modes-v1" or len(resume.get("states", [])) < 3:
            raise ValueError("resume report lacks the verified three-state secondary-mode prefix")
        h = b.Hexagon("even", 45, 48)
        states = []
        for expected, state in zip(APPROVED_STATES, resume["states"][:3]):
            if (state.get("label"), float(state.get("gain")), state.get("field", {}).get("path")) != (expected[0], expected[1], expected[2]):
                raise ValueError("resume prefix order, gain, or field path mismatch")
            states.append(validate_resume_state(state, args.input_root / Path(state["field"]["path"]), h))
    branch = load_json(args.branch_report)
    if branch.get("format") != "bressloff-branch-tangents-v1":
        raise ValueError("invalid branch-tangents report format")
    branch_path, branch_gain, branch_label, branch_step = final_branch_state(branch, args.branch_dir)
    branch_row = analyze_state(branch_path, branch_gain, branch_label, args.data_dir, marker,
                               Path(f"Figure38-117/branch_tangents/switched-step-{branch_step:03d}.npy"))
    branch_row["branch_report"] = {"path": "reports/bressloff-branch-tangents.json",
                                   "sha256": digest(args.branch_report), "step": branch_step, "gain": branch_gain}
    states.append(branch_row)
    report = {
        "format": "bressloff-secondary-modes-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "implementation_status": "bounded N45 one-cell secondary-mode diagnostic with validated resume and final branch-tangents extension",
        "public_claim_level": "finite-grid candidate screening; no completeness or global branch claim",
        "retained_orientations": 48, "bias": 0.01, "cell_grid": 45,
        "evidence": "Three approved 1.15/1.16 spectra either regenerated from source arrays or resumed after order, gain, path, hash, and 5N/7N guard validation, plus one final branch-tangents 3N/5N spectrum with unprojected J residuals and translation overlaps.",
        "states": states,
        "limits": [
            "Only four saved fields are sampled; this does not establish a continuous crossing or completeness.",
            "The sparse solver returns eight modes by largest real part; closest-to-zero is selected only among returned modes with translation overlap squared below the stated threshold.",
            "5N spectra are checks on the same saved fields, not a 5N continuation of eigenvectors or a continuum result.",
        ],
        "next_discriminating_step": "At the smallest closest-to-zero nontranslation rate, add a midpoint field and repeat 3N/5N spectra with explicit mode overlap tracking and independent 5N residual checks.",
        "source_provenance": {"approved_prefix": [{"field": p, "gain": g, "source_report": s, "sha256": EXPECTED_RESUME_HASHES[p]} for _label, g, p, s in APPROVED_STATES], "branch_report": "reports/bressloff-branch-tangents.json"},
        "reproducible_cli": "python tools/bressloff_secondary_modes.py --resume-report reports/bressloff-secondary-modes.json --branch-dir Figure38-117/branch_tangents --data-dir Figure38-117/secondary_modes --out reports/bressloff-secondary-modes.json --pause-marker Figure38-117/PAUSE-DEC15",
        "from_scratch_cli": "python tools/bressloff_secondary_modes.py --from-scratch --input-root . --branch-dir Figure38-117/branch_tangents --data-dir Figure38-117/secondary_modes --out reports/bressloff-secondary-modes.json --pause-marker Figure38-117/PAUSE-DEC15",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.data_dir.joinpath("status.txt").write_text(
        f"completed pid={os.getpid()} report={args.out.as_posix()} outputs={args.data_dir.as_posix()}\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
