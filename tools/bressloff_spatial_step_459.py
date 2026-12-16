"""Integrate a validated N423-to-N459 spatial step.

Import is side-effect-free.  The adapter reuses the verified 1.20
implementation for the N423 baseline, endpoint construction, transfer
integration, comparisons, and shell motion.  N459 calls require the generated
Figure38-122 field and mode sidecars and never synthesize missing measurements.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import bressloff_spatial_step as previous
import bressloff_spatial_modes_459 as current_modes
from bressloff_angular_rate import BIAS, MU, Q, SHIFT
from bressloff_cross_budget import verify
from bressloff_continuum import schedule

N, M, P = 459, 96, 3 * 459
ORDER = int(schedule(Q, N)["nodes"])
MODES = ("first", "neighbor")
FIELD_REL = Path("Figure38-122/spatial_459/m96-459.npy")
FIELD_RESULT_REL = Path("Figure38-122/spatial_459/result.json")
MODE_DIR_REL = Path("Figure38-122/spatial_modes_459")
WARM_DIR_REL = Path("Figure38-120/spatial_modes_423")
ROW_KEYS = ("n", "m", "field_sha256", "vector_sha256", "vector", "rate",
            "residual", "field", "radius", "transfer")
TARGET = 1e-11


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _repo_report(name):
    return _read(Path(__file__).resolve().parents[1] / "reports" / name)


def _check_common(record, label, *, shift=SHIFT, allow_shift_omission=False):
    expected = {"n": N, "m": M, "p": P, "q": Q, "mu": MU, "bias": BIAS,
                "shift": list(shift), "aperture_nodes": ORDER}
    for key, value in expected.items():
        if key == "shift" and key not in record and allow_shift_omission:
            continue
        if record.get(key) != value:
            raise ValueError(f"{label}: {key} mismatch")


def _check_array(path, shape, label):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label} is unavailable: {path.name}")
    value = np.load(path, allow_pickle=False, mmap_mode="r")
    if value.shape != shape or value.dtype != np.float64 or not np.isfinite(value).all():
        raise ValueError(f"{label} must be finite float64 with shape {shape}")
    return path


def _field(root):
    root = Path(root)
    field_path = root / FIELD_REL
    result_path = root / FIELD_RESULT_REL
    _check_array(field_path, (N, N, M), "N459 corrected field")
    result = current_modes._field_result(field_path, result_path)
    _check_common(result, "N459 field", shift=(0.0, 0.0), allow_shift_omission=True)
    field_shift = result.get("shift", [0.0, 0.0])
    if (result.get("stationary_solve_performed") is not True
            or field_shift != [0.0, 0.0]
            or result.get("output_sha256") != sha256(field_path)
            or result.get("fine_diagnostic_p") != 5 * N
            or result.get("input_sha256") != _repo_report("bressloff-spatial-423.json")["output_sha256"]):
        raise ValueError("N459 field provenance, unshifted status, or source hash failed")
    fresh = result.get("fresh_map_validation", {})
    fine = result.get("fine_residual_diagnostic", {})
    if any(not (0 <= float(row.get("max", np.inf)) <= 1e-12) for row in (fresh, fine)):
        raise ValueError("N459 field 3N/5N maximum residual exceeds target")
    return field_path, result


def _mode(root, mode, field_path):
    if mode not in MODES:
        raise ValueError("mode must be first or neighbor")
    root = Path(root)
    report_path = root / MODE_DIR_REL / f"{mode}-459.json"
    vector_path = root / MODE_DIR_REL / f"{mode}-459.npy"
    report = current_modes._verified_pair(root / MODE_DIR_REL, mode)
    warm_path = root / WARM_DIR_REL / f"{mode}-423.npy"
    first_sidecar = root / MODE_DIR_REL / "first-459.json" if mode == "neighbor" else None
    current_modes.validate_mode_sidecar(
        report_path, mode, vector_path, field_path=field_path,
        warm_path=warm_path, first_sidecar=first_sidecar)
    _check_common(report, f"N459 {mode} mode")
    _check_array(vector_path, (N, N, M), f"N459 {mode} vector")
    pair = report.get("eigenpair") or {}
    input_meta = report.get("input") or {}
    warm_meta = report.get("warm_start") or {}
    warm_report = _repo_report("bressloff-spatial-modes-423.json")[mode]
    expected_warm_hash = warm_report["eigenpair"]["vector_sha256"]
    if (report.get("status") != "converged" or report.get("output_written") is not True
            or input_meta.get("sha256") != sha256(field_path)
            or pair.get("vector_sha256") != sha256(vector_path)
            or input_meta.get("shape") != [N, N, M]
            or input_meta.get("dtype") != "float64"
            or warm_meta.get("sha256") != expected_warm_hash
            or warm_meta.get("source_n") != 423
            or not warm_path.is_file() or sha256(warm_path) != expected_warm_hash):
        raise ValueError(f"N459 {mode} input/output/warm signature failed")
    if mode == "first":
        checks = ("eigen_residual",)
    else:
        first = _read(root / MODE_DIR_REL / "first-459.json")
        checks = ("projected_residual", "original_full_unprojected_residual")
        if (report.get("saved_mode", {}).get("sha256") !=
                (first.get("eigenpair") or {}).get("vector_sha256")
                or not 0 <= float(pair.get("d_weighted_orthogonality", np.inf)) < 1e-10):
            raise ValueError("N459 neighbor projection is not tied to first mode")
    if any(not 0 <= float(pair.get(key, np.inf)) < TARGET for key in checks):
        raise ValueError(f"N459 {mode} residual exceeds target")
    item = previous.endpoint(N, M, input_meta["sha256"],
                             f"{MODE_DIR_REL.as_posix()}/{mode}-459.npy", pair)
    return item, FIELD_REL.as_posix()


def input_for(n, mode, root=None):
    """Return a spatial-step endpoint and source path for N423 or N459."""
    if n == 423:
        return previous.input_for(n, mode)
    if n != N:
        raise ValueError("only N423 control and N459 target are supported")
    if mode not in MODES:
        raise ValueError("mode must be first or neighbor")
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    field_path, _ = _field(root)
    return _mode(root, mode, field_path)


def integrate(item, root, source):
    """Reuse the 1.20 transfer integration with the N459 endpoint."""
    return previous.integrate(item, Path(root), source)


def _guard_previous(root):
    """Guard copied N423 transfers against the original reports and modes."""
    old = _repo_report("bressloff-spatial-step.json")
    if old.get("q") != Q or old.get("mu") != MU or old.get("bias") != BIAS or old.get("shift") != list(SHIFT):
        raise ValueError("1.20 spatial-step parameter guard failed")
    guarded = {}
    for mode in MODES:
        expected, source = previous.input_for(423, mode)
        row = old.get("rows", {}).get(f"423-{mode}")
        if row is None or any(row.get(key) != expected.get(key) for key in
                              ("n", "m", "field_sha256", "vector_sha256", "rate", "residual")):
            raise ValueError(f"copied 1.20 {mode} row differs from original N423 mode")
        verify(expected, source, row)
        transfer = row.get("transfer") or {}
        if (transfer.get("n") != 423 or transfer.get("m") != M
                or transfer.get("aperture_nodes") != int(schedule(Q, 423)["nodes"])
                or transfer.get("original_metric_residual") != row["residual"]
                or row.get("field") != source):
            raise ValueError(f"copied 1.20 {mode} transfer provenance failed")
        for relative in (source, expected["vector"]):
            candidate = Path(root) / relative
            if candidate.exists() and sha256(candidate) != expected.get(
                    "field_sha256" if relative == source else "vector_sha256"):
                raise ValueError(f"original N423 hash failed for {mode}: {relative}")
        if any((Path(root) / relative).exists() for relative in (source, expected["vector"])) and not all(
                (Path(root) / relative).is_file() for relative in (source, expected["vector"])):
            raise ValueError(f"only part of the original N423 pair is available for {mode}")
        guarded[mode] = row
    return old, guarded


def _motion(root, mode):
    old_item, _ = previous.input_for(423, mode)
    old_path = Path(root) / old_item["vector"]
    new_path = Path(root) / f"{MODE_DIR_REL.as_posix()}/{mode}-459.npy"
    if sha256(old_path) != old_item["vector_sha256"]:
        raise ValueError("original N423 vector hash failed during motion check")
    if sha256(new_path) == old_item["vector_sha256"]:
        raise ValueError("N459 vector unexpectedly equals N423 vector")
    return previous.motion(np.load(old_path, allow_pickle=False, mmap_mode="r"),
                           np.load(new_path, allow_pickle=False, mmap_mode="r"))


def assemble(root, transfers):
    """Assemble exact spatial-step rows and 423-to-459 diagnostics.

    Forecast scoring is intentionally absent; this function reports only the
    measured refinement comparison, integration interval, and shell motion.
    """
    root = Path(root)
    _, baseline = _guard_previous(root)
    rows = {f"423-{mode}": baseline[mode] for mode in MODES}
    changes = {}
    for mode in MODES:
        if mode not in transfers:
            raise ValueError(f"missing N459 {mode} transfer")
        item, source = input_for(N, mode, root)
        row = transfers[mode]
        if tuple(row) != tuple(ROW_KEYS) and set(row) != set(ROW_KEYS):
            raise ValueError("N459 transfer row does not match spatial-step schema")
        verify(item, source, row)
        if row.get("transfer", {}).get("n") != N:
            raise ValueError(f"N459 {mode} transfer grid mismatch")
        rows[f"459-{mode}"] = row
        changes[f"459-{mode}"] = {
            "comparison": previous.compare(rows[f"423-{mode}"], row),
            "motion": _motion(root, mode),
        }
    return {
        "format": "bressloff-spatial-step-v1",
        "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
        "implementation_status": "assembled verified N423-to-N459 spatial step",
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "stability_claim_allowed": False, "q": Q, "mu": MU, "bias": BIAS,
        "shift": list(SHIFT), "aperture_nodes": ORDER, "rows": rows, "changes": changes,
        "forecast": None,
        "limits": [
            "Rows are built only from the validated N423 and N459 field and mode sidecars; values are not synthesized.",
            "The comparison reports raw solver residual/rate changes separately from transfer-radius uncertainty and records centered-vector motion.",
            "Targeted first/neighbor modes do not establish a full spectrum, stability, calibration, or continuum claim; forecast scoring is outside this API.",
            "The N423 control is copied only after report-level and, when present, original-array hash guards."],
        "reproducible_cli": "python tools/bressloff_spatial_step_459.py --root . --out reports/bressloff-spatial-step-459.json",
    }


def run(root):
    transfers = {}
    for mode in MODES:
        item, source = input_for(N, mode, root)
        transfers[mode] = integrate(item, root, source)
    return assemble(root, transfers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
