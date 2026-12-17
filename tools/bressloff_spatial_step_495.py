"""Prepare the Figure38 N459-to-N495 M96 spatial comparison.

This adapter performs no solve and no numerical integration during preparation.
When real N495 field and mode sidecars are installed, ``run`` validates them,
performs the two requested transfer integrations, and writes the report.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

N, M, P = 495, 96, 1485
OLD_N = 459
Q, MU, BIAS = 1.0036017573926368, 0.9953930048807454, 0.01
SHIFT = (0.009003755154396532, 0.004017676080134898)
ORDER = 4698
OLD_ORDER = 4349
MODES = ("first", "neighbor")
RATE_THRESHOLD = 0.001
MODE_RESIDUAL = 1e-11
ORTHOGONALITY = 1e-10
FIELD_REL = Path("Figure38-124/spatial_495/m96-495.npy")
FIELD_RESULT_REL = Path("Figure38-124/spatial_495/result.json")
MODE_DIR_REL = Path("Figure38-124/spatial_modes_495")
OLD_FIELD_REL = Path("Figure38-122/spatial_459/m96-459.npy")
OLD_MODE_DIR_REL = Path("Figure38-122/spatial_modes_459")
PAUSE_REL = (Path("Figure38-123/PAUSE"), Path("Figure38-124/PAUSE"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def schedule_nodes():
    return ORDER


def residual_ok(value, limit):
    try:
        return bool(np.isfinite(float(value)) and 0 <= float(value) <= limit)
    except (TypeError, ValueError):
        return False


def _strict_residual_ok(value, limit):
    if isinstance(value, (bool, np.bool_)):
        return False
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(value) and 0 <= value < limit)


def _unit_norm_ok(value, tolerance=1e-10):
    if isinstance(value, (bool, np.bool_)):
        return False
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(value) and abs(value - 1.0) <= tolerance)


def _pause_check(root):
    present = [str(path) for path in PAUSE_REL if (Path(root) / path).exists()]
    if present:
        raise RuntimeError("PAUSE sentinel present")


def _project_root(root=None, reports=None):
    candidates = []
    loaded = sys.modules.get("bressloff_refinement_budget")
    if loaded is not None and getattr(loaded, "__file__", None):
        candidates.append(Path(loaded.__file__).resolve().parents[1])
    if os.environ.get("BRESSLOFF_PROJECT_ROOT"):
        candidates.append(Path(os.environ["BRESSLOFF_PROJECT_ROOT"]))
    if reports is not None:
        candidates.append(Path(reports).resolve().parent)
    if root is not None:
        candidates.append(Path(root))
    candidates.extend([Path.cwd(), *Path.cwd().parents])
    for candidate in candidates:
        if (candidate / "tools" / "bressloff_refinement_budget.py").is_file():
            return candidate.resolve()
    raise FileNotFoundError("installed generated project tools were not found")


def _reports(root=None, reports=None):
    if reports is not None:
        return Path(reports).resolve()
    project = _project_root(root=root)
    module = _load_tool("bressloff_refinement_budget", project)
    return Path(module.__file__).resolve().parents[1] / "reports"


def _repo_tools(repo_root):
    tools = str(Path(repo_root) / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    return tools


def _load_tool(name, project_root=None, reports=None, root=None):
    project = _project_root(root=project_root or root, reports=reports)
    _repo_tools(project)
    return importlib.import_module(name)


def _validate_array(path, shape, label):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label} is unavailable: {path}")
    value = np.load(path, allow_pickle=False, mmap_mode="r")
    if value.shape != shape or value.dtype != np.float64 or not np.isfinite(value).all():
        raise ValueError(f"{label} must be finite float64 with shape {shape}")
    return path


def validate_vector(path, shape, label):
    path = _validate_array(path, shape, label)
    value = np.load(path, allow_pickle=False, mmap_mode="r")
    norm = float(np.linalg.norm(value.ravel()))
    if not np.isfinite(norm) or abs(norm - 1.0) > 1e-10:
        raise ValueError(f"{label} is not unit normalized")
    return path


def _validate_field_sidecar(sidecar, field, *, old_report=None):
    document = read_json(sidecar)
    required = {"n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS,
                "aperture_nodes": ORDER, "fine_diagnostic_p": 5 * N,
                "stationary_solve_performed": True}
    if any(document.get(key) != value for key, value in required.items()):
        raise ValueError("N495 field sidecar metadata mismatch")
    if document.get("output_sha256") != sha256(field):
        raise ValueError("N495 field output hash mismatch")
    if document.get("input_sha256") != old_report.get("output_sha256"):
        raise ValueError("N459-to-N495 field provenance mismatch")
    if not residual_ok(document.get("fresh_map_validation", {}).get("max"), 1e-12):
        raise ValueError("N495 stationary residual exceeds 1e-12")
    if not residual_ok(document.get("fine_residual_diagnostic", {}).get("max"), 1e-12):
        raise ValueError("N495 fine residual exceeds 1e-12")
    if not residual_ok(document.get("inversion_validation", {}).get("max"), 1e-12):
        raise ValueError("N495 inversion residual exceeds 1e-12")
    return document


def validate_mode_sidecar(sidecar, mode, vector, *, field_hash=None, first_hash=None, warm_hash=None):
    if mode not in MODES:
        raise ValueError("mode must be first or neighbor")
    document = read_json(sidecar)
    required = {"format": "bressloff-spatial-modes-495-v1",
                "aggregate_version": "bressloff-spatial-modes-495-aggregate-v1",
                "mode_schema": "step124-first-neighbor-v1",
                "model_family": "bressloff_orientation_hypercolumn",
                "source_key": "bressloff-2001", "status": "converged",
                "phase": mode,
                "kind": mode, "n": N, "m": M, "p": P, "q": Q, "mu": MU,
                "bias": BIAS, "shift": list(SHIFT), "aperture_nodes": ORDER,
                "response_grid": "3N", "field_provenance_grid": "5N",
                "target_residual": MODE_RESIDUAL}
    if any(document.get(key) != value for key, value in required.items()) or document.get("output_written") is not True:
        raise ValueError(f"{mode} sidecar metadata mismatch")
    flags = document.get("false_claim_flags") or {}
    if any(flags.get(key) is not False for key in ("calibration_claim_allowed", "stability_claim_allowed")):
        raise ValueError(f"{mode} false-claim flags are unsafe")
    field_meta = document.get("input") or {}
    if (field_meta.get("shape") != [N, N, M] or field_meta.get("dtype") != "float64"
            or not isinstance(field_meta.get("sha256"), str)):
        raise ValueError(f"{mode} field provenance metadata is malformed")
    if field_hash is not None and field_meta.get("sha256") != field_hash:
        raise ValueError(f"{mode} field hash mismatch")
    warm_meta = document.get("warm_start") or {}
    if (warm_meta.get("shape") != [OLD_N, OLD_N, M]
            or warm_meta.get("source_n") != OLD_N
            or not isinstance(warm_meta.get("sha256"), str)):
        raise ValueError(f"{mode} warm-start provenance metadata is malformed")
    if warm_hash is not None and warm_meta.get("sha256") != warm_hash:
        raise ValueError(f"{mode} warm-start hash mismatch")
    pair = document.get("eigenpair") or {}
    if pair.get("vector_sha256") != sha256(vector):
        raise ValueError(f"{mode} vector hash mismatch")
    if not _unit_norm_ok(pair.get("vector_norm")):
        raise ValueError(f"{mode} vector normalization failed")
    try:
        rate = pair["shifted_rate"]
        if isinstance(rate, (bool, np.bool_)) or not np.isfinite(float(rate)):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{mode} shifted rate is not finite") from None
    independent = pair.get("independent_check") or {}
    for key in ("physical_residual", "metric_residual"):
        if not _strict_residual_ok(independent.get(key), MODE_RESIDUAL):
            raise ValueError(f"{mode} residual exceeds 1e-11: {key}")
    checks = ["eigen_residual"] if mode == "first" else ["projected_residual", "original_full_unprojected_residual"]
    for key in checks:
        if not _strict_residual_ok(pair.get(key), MODE_RESIDUAL):
            raise ValueError(f"{mode} residual exceeds 1e-11: {key}")
    if mode == "neighbor":
        if not _strict_residual_ok(pair.get("d_weighted_orthogonality"), ORTHOGONALITY):
            raise ValueError("neighbor weighted orthogonality exceeds 1e-10")
        if first_hash is not None and (document.get("saved_mode") or {}).get("sha256") != first_hash:
            raise ValueError("neighbor is linked to a different first mode")
    return document


def validate_linkage(first, neighbor):
    if (neighbor.get("saved_mode") or {}).get("sha256") != (first.get("eigenpair") or {}).get("vector_sha256"):
        raise ValueError("neighbor saved-mode hash mismatch")
    if not _strict_residual_ok((neighbor.get("eigenpair") or {}).get("d_weighted_orthogonality"), ORTHOGONALITY):
        raise ValueError("neighbor weighted orthogonality exceeds 1e-10")


def input_for(n, mode, root, reports=None):
    if n != N or mode not in MODES:
        raise ValueError("only N495 first and neighbor inputs are supported")
    root = Path(root)
    report_dir = _reports(root, reports)
    old = read_json(report_dir / "bressloff-spatial-step-459.json")
    old_modes = read_json(report_dir / "bressloff-spatial-modes-459.json")
    old_field = old["rows"]["459-first"]["field_sha256"]
    field = _validate_array(root / FIELD_REL, (N, N, M), "N495 field")
    field_doc = _validate_field_sidecar(root / FIELD_RESULT_REL, field, old_report={"output_sha256": old_field})
    field_hash = sha256(field)
    vector = root / MODE_DIR_REL / f"{mode}-495.npy"
    validate_vector(vector, (N, N, M), f"N495 {mode} vector")
    first_vector = root / MODE_DIR_REL / "first-495.npy"
    first_doc = None
    if mode == "neighbor":
        first_doc = read_json(root / MODE_DIR_REL / "first-495.json")
        validate_mode_sidecar(root / MODE_DIR_REL / "first-495.json", "first", first_vector,
                              field_hash=field_hash,
                              warm_hash=old_modes["first"]["eigenpair"]["vector_sha256"])
    document = validate_mode_sidecar(root / MODE_DIR_REL / f"{mode}-495.json", mode, vector,
                                     field_hash=field_hash,
                                     first_hash=sha256(first_vector) if mode == "neighbor" else None,
                                     warm_hash=old_modes[mode]["eigenpair"]["vector_sha256"])
    if mode == "neighbor":
        validate_linkage(first_doc, document)
    pair = document["eigenpair"]
    item = {"n": N, "m": M, "field_sha256": field_hash,
            "vector_sha256": pair["vector_sha256"],
            "vector": (MODE_DIR_REL / f"{mode}-495.npy").as_posix(),
            "rate": float(pair["shifted_rate"]),
            "residual": float((pair.get("independent_check") or {}).get("metric_residual", pair.get("metric_residual"))),
            "field": FIELD_REL.as_posix()}
    return item, FIELD_REL.as_posix()


def check_transfer_radius(transfer, *, n=N, m=M, order=ORDER):
    required = ("n", "m", "aperture_nodes", "slope_floor", "metric_norm_sq",
                "alias_10n", "slope_operator_difference_3n_10n",
                "slope_vector_difference_3n_10n", "aperture_vector_bound",
                "connectivity_norm_bound", "integration_radius_only",
                "transferred_radius", "original_metric_residual")
    if any(key not in transfer or not np.isfinite(float(transfer[key])) for key in required):
        raise ValueError("transfer is incomplete or non-finite")
    if (transfer["n"], transfer["m"], transfer["aperture_nodes"]) != (n, m, order):
        raise ValueError("transfer grid mismatch")
    if not (0 <= transfer["integration_radius_only"] <= transfer["transferred_radius"]):
        raise ValueError("transfer radii are invalid")
    mode_transfer = _load_tool("bressloff_mode_transfer")
    tail = transfer["alias_10n"]
    slope_error = transfer["slope_operator_difference_3n_10n"] + tail
    action_error = MU * (transfer["aperture_vector_bound"] + transfer["connectivity_norm_bound"]
                         * (transfer["slope_vector_difference_3n_10n"] + tail))
    for key, residual in (("integration_radius_only", 0.0),
                          ("transferred_radius", transfer["original_metric_residual"])):
        expected = mode_transfer.transfer_radius(
            residual, transfer["slope_floor"], slope_error, action_error,
            transfer["metric_norm_sq"])
        if not math.isclose(transfer[key], expected, rel_tol=1e-13, abs_tol=0.0):
            raise ValueError(f"{key} differs from recorded transfer components")


def _refinement_record(item):
    record = dict(item)
    record.pop("field", None)
    return record


def _transfer_source(source):
    return Path(source).as_posix()


def integrate(item, root, source):
    root, source = Path(root), _transfer_source(source)
    field = root / source
    vector = root / item["vector"]
    if sha256(field) != item["field_sha256"] or sha256(vector) != item["vector_sha256"]:
        raise ValueError("transfer source hash mismatch")
    budget = _load_tool("bressloff_refinement_budget", root=root)
    transferred = budget.integrate(_refinement_record(item), root, source)
    transfer = transferred["transfer"]
    check_transfer_radius(transfer)
    if transferred.get("field") != source or transferred.get("radius") != transfer["transferred_radius"]:
        raise ValueError("installed transfer integration returned mismatched provenance")
    return transferred


def compare_rates(coarse, fine, reports=None):
    refinement = _load_tool("bressloff_refinement_budget", reports=reports)
    result = refinement.compare(coarse, fine)
    if result["axis"] != "space" or result["integrated"]["classification"] not in {"below", "above", "unresolved"}:
        raise ValueError("installed spatial comparison schema is invalid")
    return result


def motion(x, y, project_root=None, reports=None):
    spatial = _load_tool("bressloff_spatial_step", project_root=project_root, reports=reports)
    return spatial.motion(x, y)


def _verify_previous(root, reports):
    report_dir = _reports(root, reports)
    previous = read_json(report_dir / "bressloff-spatial-step-459.json")
    old_step = _load_tool("bressloff_spatial_step_459", reports=report_dir, root=root)
    for n, order in ((423, 4002), (OLD_N, OLD_ORDER)):
        for mode in MODES:
            expected, source = old_step.input_for(n, mode, root)
            row = previous["rows"][f"{n}-{mode}"]
            if any(row.get(key) != expected.get(key) for key in
                   ("n", "m", "field_sha256", "vector_sha256", "rate", "residual")):
                raise ValueError(f"previous {n} {mode} endpoint differs from installed sidecar")
            if row.get("field") != source or row["transfer"].get("original_metric_residual") != row["residual"]:
                raise ValueError(f"previous {n} {mode} provenance mismatch")
            if row["transfer"].get("transferred_radius") != row["radius"]:
                raise ValueError("previous transfer radius was tampered")
            check_transfer_radius(row["transfer"], n=n, m=M, order=order)
            field_path, vector_path = Path(root) / source, Path(root) / expected["vector"]
            if sha256(field_path) != expected["field_sha256"] or sha256(vector_path) != expected["vector_sha256"]:
                raise ValueError(f"previous {n} {mode} array hash mismatch")
            vector = np.load(vector_path, allow_pickle=False, mmap_mode="r")
            norm = float(np.linalg.norm(vector.ravel()))
            if not np.isfinite(norm) or abs(norm - 1.0) > 1e-10:
                raise ValueError(f"previous {n} {mode} vector norm mismatch")
    if previous["rows"]["459-first"]["field_sha256"] != previous["rows"]["459-neighbor"]["field_sha256"]:
        raise ValueError("previous modes use different fields")
    return previous


def _motion(root, mode, reports=None):
    old = np.load(root / OLD_MODE_DIR_REL / f"{mode}-459.npy", allow_pickle=False, mmap_mode="r")
    new = np.load(root / MODE_DIR_REL / f"{mode}-495.npy", allow_pickle=False, mmap_mode="r")
    return motion(old, new, reports=reports)


def _retained_motion(previous):
    changes = previous.get("changes", {})
    result = {}
    for mode in MODES:
        entry = changes.get(f"459-{mode}") or {}
        if not isinstance(entry.get("motion"), dict):
            raise ValueError(f"missing retained {mode} motion")
        result[mode] = entry["motion"]
    return result


def assemble(root, transfers, reports=None):
    root = Path(root)
    _pause_check(root)
    report_dir = _reports(root, reports)
    previous = _verify_previous(root, report_dir)
    rows = {"459-" + mode: previous["rows"]["459-" + mode] for mode in MODES}
    for mode in MODES:
        item, source = input_for(N, mode, root, report_dir)
        if mode not in transfers or transfers[mode].get("field") != source:
            raise ValueError(f"missing or mismatched N495 {mode} transfer")
        if transfers[mode]["transfer"]["transferred_radius"] != transfers[mode]["radius"]:
            raise ValueError("new transfer radius was tampered")
        check_transfer_radius(transfers[mode]["transfer"])
        if any(transfers[mode].get(key) != item.get(key) for key in ("field_sha256", "vector_sha256", "rate", "residual")):
            raise ValueError("new transfer endpoint differs from sidecar")
        rows["495-" + mode] = transfers[mode]
    return {"format": "bressloff-spatial-step-495-v1", "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": "assembled verified N459-to-N495 spatial comparison",
            "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
            "calibration_claim_allowed": False, "stability_claim_allowed": False, "n": N, "m": M,
            "q": Q, "mu": MU, "bias": BIAS, "shift": list(SHIFT), "aperture_nodes": ORDER,
            "rows": rows, "comparisons": {mode: compare_rates(rows[f"459-{mode}"], rows[f"495-{mode}"], report_dir) for mode in MODES},
            "motion": {"retained_459": _retained_motion(previous),
                       "new_495": {mode: _motion(root, mode, report_dir) for mode in MODES}},
            "source_digests": {"n459_field": rows["459-first"]["field_sha256"],
                               "n495_field": rows["495-first"]["field_sha256"],
                               "n459_modes": {mode: rows[f"459-{mode}"]["vector_sha256"] for mode in MODES},
                               "n495_modes": {mode: rows[f"495-{mode}"]["vector_sha256"] for mode in MODES}},
            "cross_budget": {"denominator": "finer rate magnitude", "threshold": RATE_THRESHOLD,
                             "integration_uncertainty_included": True},
            "unresolved_limits": ["Only first and deflated neighbor modes are compared.",
                                   "No integration, solve, stability, calibration, continuum, or full-spectrum claim follows."],
            "reproducible_cli": "python tools/bressloff_spatial_step_495.py --root . --reports reports --out reports/bressloff-spatial-step-495.json"}


def preparation_contract():
    return {"format": "bressloff-spatial-step-495-v1", "status": "preparation_only", "n": N, "m": M,
            "p": P, "aperture_nodes": ORDER, "shift": list(SHIFT), "modes": list(MODES),
            "new_integrations": ["495-first", "495-neighbor"], "production_report": None,
            "calibration_claim_allowed": False, "stability_claim_allowed": False}


def run(root, reports=None):
    root = Path(root)
    _pause_check(root)
    report_dir = _reports(root, reports)
    _load_tool("bressloff_refinement_budget", reports=report_dir, root=root)
    transfers = {}
    for mode in MODES:
        item, source = input_for(N, mode, root, reports)
        transfers[mode] = integrate(item, root, source)
    return assemble(root, transfers, reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(preparation_contract(), indent=2))
        return
    if args.out is None:
        parser.error("--out is required unless --prepare is used")
    result = run(args.root, args.reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "assembled", "out": args.out.as_posix()}))


if __name__ == "__main__":
    main()
