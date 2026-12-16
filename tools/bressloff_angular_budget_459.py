"""Compare angular and spatial sensitivity at N279 and N459.

This adapter performs no field or eigenmode solve. It validates generated
N459/M120 artifacts, integrates exactly the two new M120
transfers, and combines them with the four N279 controls and the two N459/M96
rows from the generated reports.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

from bressloff_angular_rate import BIAS, MU, Q, SHIFT
from bressloff_continuum import schedule
from bressloff_refinement_budget import compare as refinement_compare
from bressloff_refinement_budget import endpoint as make_endpoint
from bressloff_refinement_budget import integrate as integrate_transfer
from bressloff_mode_transfer import transfer_radius
import bressloff_spatial_step_459 as spatial_step

N, M, SOURCE_M = 459, 120, 96
P, ORDER, BENCHMARK = 3 * N, int(schedule(Q, N)["nodes"]), 0.001
TARGET = 1e-11
MODES = ("first", "neighbor")
ROW_KEYS = ("n", "m", "field_sha256", "vector_sha256", "vector",
            "rate", "residual", "field", "radius", "transfer")
FIELD_REL = Path("Figure38-123/angular_459/m120-459.npy")
FIELD_RESULT_REL = Path("Figure38-123/angular_459/result.json")
MODE_DIR_REL = Path("Figure38-123/angular_modes_459")


def default_reports():
    """Return the generated repository reports directory, independent of arrays."""
    return Path(spatial_step.__file__).resolve().parents[1] / "reports"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def repo_report(reports, name):
    return read_json(Path(reports) / name)


def _common(record, label, m=M):
    expected = {"n": N, "m": m, "p": P, "q": Q, "mu": MU,
                "bias": BIAS, "aperture_nodes": ORDER}
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{label}: {key} mismatch")


def _array(path, shape, label):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label} is unavailable: {path}")
    value = np.load(path, allow_pickle=False, mmap_mode="r")
    if value.shape != shape or value.dtype != np.float64 or not np.isfinite(value).all():
        raise ValueError(f"{label} must be finite float64 with shape {shape}")
    return path


def _field(root, reports):
    root = Path(root)
    field = _array(root / FIELD_REL, (N, N, M), "N459 M120 field")
    result = read_json(root / FIELD_RESULT_REL)
    _common(result, "N459 M120 field")
    prior = repo_report(reports, "bressloff-spatial-459.json")
    if (result.get("stationary_solve_performed") is not True
            or result.get("shift", [0.0, 0.0]) != [0.0, 0.0]
            or result.get("output_sha256") != sha256(field)
            or result.get("input_sha256") != prior.get("output_sha256")
            or result.get("source_m") != 96
            or result.get("fine_diagnostic_p") != 5 * N):
        raise ValueError("N459 M120 field provenance or stationary metadata failed")
    for key in ("fresh_map_validation", "fine_residual_diagnostic"):
        if not 0 <= float(result.get(key, {}).get("max", math.inf)) <= 1e-12:
            raise ValueError(f"N459 M120 {key} failed")
    return field


def _finite(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def validate_mode_document(document, mode, field_hash, vector_hash, first_vector_hash=None):
    """Validate the exact generated M120 sidecar schema without loading arrays."""
    if mode not in MODES:
        raise ValueError("mode must be first or neighbor")
    required = {"status": "converged", "output_written": True, "phase": mode,
                "kind": mode, "n": N, "m": M, "p": P, "q": Q, "mu": MU,
                "bias": BIAS, "shift": list(SHIFT), "aperture_nodes": ORDER,
                "target_residual": TARGET, "format": "bressloff-angular-modes-459-v1",
                "model_family": "bressloff_orientation_hypercolumn",
                "source_key": "bressloff-2001", "response_grid": "3N",
                "field_provenance_grid": "5N"}
    if any(document.get(key) != value for key, value in required.items()):
        raise ValueError(f"{mode} sidecar metadata mismatch")
    flags = document.get("false_claim_flags") or {}
    if any(flags.get(key) is not False for key in
           ("calibration_claim_allowed", "stability_claim_allowed", "source_figure_claim_allowed")):
        raise ValueError(f"{mode} sidecar false-claim flags are unsafe")
    input_meta, warm_meta = document.get("input") or {}, document.get("warm_start") or {}
    if (input_meta.get("file") != "m120-459.npy"
            or input_meta.get("sha256") != field_hash
            or input_meta.get("shape") != [N, N, M]
            or input_meta.get("dtype") != "float64"
            or not isinstance(warm_meta.get("sha256"), str)
            or not isinstance(warm_meta.get("file"), str)
            or warm_meta.get("shape") != [N, N, SOURCE_M]
            or warm_meta.get("source_n") != N or warm_meta.get("source_m") != SOURCE_M):
        raise ValueError(f"{mode} sidecar input or warm provenance mismatch")
    pair = document.get("eigenpair") or {}
    eigenvalue = pair.get("eigenvalue_two_I_plus_J")
    if (pair.get("vector_sha256") != vector_hash or not _finite(pair.get("shifted_rate"))
            or not isinstance(eigenvalue, list) or len(eigenvalue) != 2
            or not np.isfinite(np.asarray(eigenvalue, dtype=float)).all()):
        raise ValueError(f"{mode} sidecar vector or rate hash mismatch")
    checks = ["physical_residual", "metric_residual"]
    checks += ["eigen_residual"] if mode == "first" else [
        "projected_residual", "original_full_unprojected_residual", "d_weighted_orthogonality"]
    for key in checks:
        value = pair.get(key, (pair.get("independent_check") or {}).get(key))
        limit = 1e-10 if key == "d_weighted_orthogonality" else TARGET
        if not _finite(value) or not 0 <= float(value) < limit:
            raise ValueError(f"{mode} sidecar residual check failed: {key}")
    independent = pair.get("independent_check") or {}
    for key in ("physical_residual", "metric_residual"):
        if not _finite(independent.get(key)) or not 0 <= float(independent[key]) < TARGET:
            raise ValueError(f"{mode} independent residual check failed: {key}")
    if not _finite(pair.get("vector_norm")) or abs(float(pair["vector_norm"]) - 1.0) > 1e-8:
        raise ValueError(f"{mode} sidecar vector norm mismatch")
    if mode == "neighbor":
        saved = document.get("saved_mode") or {}
        if saved.get("file") != "first-459.npy" or saved.get("sha256") != first_vector_hash:
            raise ValueError("neighbor sidecar is linked to a stale first-mode hash")
    return document


def _mode(root, mode, field, reports=None):
    if mode not in MODES:
        raise ValueError("mode must be first or neighbor")
    root = Path(root)
    report_path = root / MODE_DIR_REL / f"{mode}-459.json"
    vector_path = root / MODE_DIR_REL / f"{mode}-459.npy"
    report = read_json(report_path)
    _common(report, f"N459 M120 {mode}")
    _array(vector_path, (N, N, M), f"N459 M120 {mode} vector")
    pair = report.get("eigenpair") or {}
    input_meta = report.get("input") or {}
    field_hash = sha256(field)
    reported_input_hash = report.get("input_sha256") or input_meta.get("sha256")
    if reported_input_hash != field_hash:
        raise ValueError(f"N459 M120 {mode} input field hash mismatch")
    first_hash = None
    if mode == "neighbor":
        first_path = root / MODE_DIR_REL / "first-459.npy"
        first_report = read_json(root / MODE_DIR_REL / "first-459.json")
        first_hash = sha256(first_path)
        validate_mode_document(first_report, "first", field_hash, first_hash)
    validate_mode_document(report, mode, field_hash, sha256(vector_path), first_hash)
    return make_endpoint(N, M, field_hash, f"{MODE_DIR_REL.as_posix()}/{mode}-459.npy", pair)


def input_for(mode, root, reports=None):
    """Return the validated N459/M120 endpoint and its field source."""
    field = _field(root, default_reports() if reports is None else reports)
    return _mode(root, mode, field, reports), FIELD_REL.as_posix()


def integrate(item, root, source):
    """Integrate one validated endpoint independently using the generated core."""
    return integrate_transfer(item, Path(root), source)


def _check_radii(transfer):
    """Reconstruct both radii from the recorded slope and action bounds."""
    keys = ("slope_floor", "metric_norm_sq", "alias_10n", "slope_operator_difference_3n_10n",
            "slope_vector_difference_3n_10n", "aperture_vector_bound", "connectivity_norm_bound",
            "integration_radius_only", "transferred_radius", "original_metric_residual")
    if any(not _finite(transfer.get(k)) or transfer[k] < 0 for k in keys):
        raise ValueError("invalid transfer component")
    tail = transfer["alias_10n"]
    delta = transfer["slope_operator_difference_3n_10n"] + tail
    action = MU * (transfer["aperture_vector_bound"] + transfer["connectivity_norm_bound"]
                   * (transfer["slope_vector_difference_3n_10n"] + tail))
    for key, residual in (("integration_radius_only", 0.0),
                          ("transferred_radius", transfer["original_metric_residual"])):
        bound = transfer_radius(residual, transfer["slope_floor"], delta, action,
                                transfer["metric_norm_sq"])
        if not math.isclose(transfer[key], bound, rel_tol=1e-13, abs_tol=0.0):
            raise ValueError(f"{key} differs from the recorded transfer components")


def _row(record, label, n, m):
    if not isinstance(record, dict) or set(record) != set(ROW_KEYS):
        raise ValueError(f"{label}: spatial-step row schema mismatch")
    if (record["n"], record["m"]) != (n, m):
        raise ValueError(f"{label}: endpoint dimensions mismatch")
    transfer = record["transfer"]
    expected_order = int(schedule(Q, n)["nodes"])
    if (transfer.get("n"), transfer.get("m"), transfer.get("aperture_nodes")) != (n, m, expected_order):
        raise ValueError(f"{label}: transfer provenance mismatch")
    if (transfer.get("original_metric_residual") != record["residual"]
            or transfer.get("transferred_radius") != record["radius"]
            or not _finite(transfer.get("integration_radius_only"))):
        raise ValueError(f"{label}: transfer uncertainty mismatch")
    if (not _finite(record.get("rate")) or not _finite(record.get("residual"))
            or not _finite(record.get("radius"))
            or not 0 <= record["residual"] <= record["radius"] < abs(record["rate"])
            or len(record.get("field_sha256", "")) != 64
            or len(record.get("vector_sha256", "")) != 64):
        raise ValueError(f"{label}: invalid rate interval")
    _check_radii(transfer)
    return record


def _control(record, label, n, m):
    expected = {"n", "m", "rate", "residual", "radius", "field_sha256", "vector_sha256"}
    if isinstance(record, dict) and set(record) == set(ROW_KEYS):
        return _row(record, label, n, m)
    if not isinstance(record, dict) or set(record) != expected or (record["n"], record["m"]) != (n, m):
        raise ValueError(f"{label}: cross-budget control schema mismatch")
    if (not _finite(record["rate"]) or not _finite(record["residual"])
            or not _finite(record["radius"])
            or not 0 <= record["residual"] <= record["radius"] < abs(record["rate"])
            or len(record["field_sha256"]) != 64 or len(record["vector_sha256"]) != 64):
        raise ValueError(f"{label}: invalid cross-budget control")
    return record


def _controls(reports):
    report = repo_report(reports, "bressloff-cross-budget.json")
    if (report.get("shift") != list(SHIFT) or report.get("q") != Q
            or report.get("mu") != MU or report.get("bias") != BIAS
            or report.get("benchmark") != BENCHMARK):
        raise ValueError("cross-budget physical parameters or benchmark mismatch")
    rows = report.get("rows", {})
    needed = {f"279-{m}-{mode}" for m in (96, 120) for mode in MODES}
    if not needed <= rows.keys():
        raise ValueError("cross-budget N279 controls are incomplete")
    result = {}
    for key in sorted(needed):
        n, m, mode = key.split("-")
        result[key] = _control(rows[key], key, int(n), int(m))
    return result


def _spatial_rows(reports):
    report = repo_report(reports, "bressloff-spatial-step-459.json")
    field_report = repo_report(reports, "bressloff-spatial-459.json")
    if (report.get("shift") != list(SHIFT) or report.get("q") != Q
            or report.get("mu") != MU or report.get("bias") != BIAS
            or report.get("aperture_nodes") != ORDER):
        raise ValueError("spatial-step physical parameters mismatch")
    rows = report.get("rows", {})
    result = {}
    for mode in MODES:
        key = f"459-{mode}"
        if key not in rows:
            raise FileNotFoundError(f"spatial-step report is not ready: {key}")
        value = _row(rows[key], key, N, 96)
        if (value.get("field_sha256") != field_report.get("output_sha256")
                or value.get("field") != "Figure38-122/spatial_459/m96-459.npy"
                or value.get("vector") != f"Figure38-122/spatial_modes_459/{mode}-459.npy"
                or len(value.get("vector_sha256", "")) != 64):
            raise ValueError(f"{key}: field or mode provenance differs from generated reports")
        result[f"459-96-{mode}"] = value
    return result


def smoke_reports(reports=None):
    """Validate the four N279 controls and two N459/M96 baseline rows."""
    reports = default_reports() if reports is None else Path(reports)
    result = _controls(reports)
    result.update(_spatial_rows(reports))
    return result


def angular_interaction(a, b, c, d):
    """Signed change in angular increment across N279 -> N459."""
    if [(r["n"], r["m"]) for r in (a, b, c, d)] != [(279, 96), (459, 96), (279, 120), (459, 120)]:
        raise ValueError("unmatched or misordered resolution rectangle")
    for row in (a, b, c, d):
        if not (math.isfinite(row["rate"]) and 0 <= row["residual"] <= row["radius"] < abs(row["rate"])):
            raise ValueError("invalid rate uncertainty")
    signed = (d["rate"] - b["rate"]) - (c["rate"] - a["rate"])
    error = sum(row["radius"] for row in (a, b, c, d))
    return {"signed": signed, "interval": [signed - error, signed + error],
            "includes_zero": abs(signed) <= error,
            "relative_abs_interval": [max(0.0, abs(signed) - error) / (abs(d["rate"]) + d["radius"]),
                                       (abs(signed) + error) / (abs(d["rate"]) - d["radius"])]}


def verify_transfer(expected, source, row):
    """Reject tampered integration rows before comparison assembly."""
    if any(row.get(key) != value for key, value in expected.items()) or row.get("field") != source:
        raise ValueError("integration data do not match the selected eigenpair")
    transfer = row.get("transfer") or {}
    if (transfer.get("n"), transfer.get("m"), transfer.get("aperture_nodes")) != (N, M, ORDER):
        raise ValueError("integration grid mismatch")
    if (transfer.get("original_metric_residual") != row.get("residual")
            or transfer.get("transferred_radius") != row.get("radius")
            or not _finite(transfer.get("integration_radius_only"))):
        raise ValueError("integration uncertainty provenance mismatch")
    if (not _finite(row.get("rate")) or not _finite(row.get("residual"))
            or not _finite(row.get("radius"))
            or not 0 <= row["residual"] <= row["radius"] < abs(row["rate"])):
        raise ValueError("integration rate interval is invalid")
    _check_radii(transfer)


def comparison_matrix(rows):
    """Return angular and spatial comparisons for both targeted modes."""
    return {
        "angular_279": {mode: refinement_compare(rows[f"279-96-{mode}"], rows[f"279-120-{mode}"])
                         for mode in MODES},
        "angular_459": {mode: refinement_compare(rows[f"459-96-{mode}"], rows[f"459-120-{mode}"])
                         for mode in MODES},
        "spatial_96": {mode: refinement_compare(rows[f"279-96-{mode}"], rows[f"459-96-{mode}"])
                       for mode in MODES},
        "spatial_120": {mode: refinement_compare(rows[f"279-120-{mode}"], rows[f"459-120-{mode}"])
                        for mode in MODES},
    }


def assemble(root, transfers, reports=None):
    """Assemble controls, N459/M96 baselines, two M120 transfers, and budgets."""
    root = Path(root)
    reports = default_reports() if reports is None else Path(reports)
    rows = _controls(reports)
    rows.update(_spatial_rows(reports))
    for mode in MODES:
        expected, source = input_for(mode, root, reports)
        if mode not in transfers:
            raise ValueError(f"missing N459 M120 {mode} transfer")
        verify_transfer(expected, source, transfers[mode])
        rows[f"459-120-{mode}"] = transfers[mode]
    for mode in MODES:
        for n in (279, 459):
            if rows[f"{n}-96-{mode}"]["field_sha256"] == rows[f"{n}-120-{mode}"]["field_sha256"]:
                raise ValueError("M96 and M120 rows unexpectedly share a field")
    comparisons = comparison_matrix(rows)
    interactions = {mode: angular_interaction(rows[f"279-96-{mode}"], rows[f"459-96-{mode}"],
                                                rows[f"279-120-{mode}"], rows[f"459-120-{mode}"])
                    for mode in MODES}
    return {"format": "bressloff-angular-budget-459-v1", "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": "assembled N279/N459 angular budget",
            "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
            "calibration_claim_allowed": False, "stability_claim_allowed": False,
            "shift": list(SHIFT), "q": Q, "mu": MU, "bias": BIAS, "benchmark": BENCHMARK,
            "denominator": "finer rate magnitude", "rows": rows, "comparisons": comparisons,
            "interactions": interactions, "forecast": None,
            "limits": ["Only the two targeted modes are compared; no full-spectrum claim follows.",
                       "Intervals include residual and transfer integration uncertainty, not equilibrium or continuum error.",
                       "Signed interaction is a rectangular finite-resolution diagnostic; no forecast fitting is performed."],
            "reproducible_cli": "python tools/bressloff_angular_budget_459.py --root . --out reports/bressloff-angular-budget-459.json"}


def run(root, reports=None):
    transfers = {}
    for mode in MODES:
        item, source = input_for(mode, root, reports)
        transfers[mode] = integrate(item, root, source)
    return assemble(root, transfers, reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reports", type=Path, help="generated repository reports directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true", help="print the input contract without reading artifacts")
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps({"format": "bressloff-angular-budget-459-v1", "status": "preparation_only",
                          "n": N, "m": M, "source_m": SOURCE_M, "p": P, "aperture_nodes": ORDER,
                          "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT), "benchmark": BENCHMARK,
                          "new_integrations": ["459-120-first", "459-120-neighbor"],
                          "controls": ["279-96-first", "279-96-neighbor", "279-120-first", "279-120-neighbor"],
                          "forecast": None}, indent=2))
        return
    result = run(args.root, args.reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
