"""Sequentially replay and export the verified M=96 alternative fields."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.signal import resample

from bressloff_angular_correct import run_alternative


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def triangle_range(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    bounds = data["triangle_bounds"]
    return dict(lower=float(bounds["normalized_field_rms_change_lower"]),
                upper=float(bounds["normalized_field_rms_change_upper"]),
                source="reports/bressloff-angular-pair.json")


def field_record(n, result, path):
    target = Path(path)
    field = np.load(target, allow_pickle=False)
    try:
        if field.dtype != np.dtype(np.float64) or field.shape != (n, n, 96):
            raise ValueError(f"invalid exported field for N={n}: {field.shape}, {field.dtype}")
        if not np.isfinite(field).all():
            raise ValueError(f"non-finite exported field for N={n}")
        actual_relative = float(result["mismatch_relative_to_interpolated"]["relative_l2"])
    finally:
        del field
    fresh = result["fresh_map_validation"]
    return dict(n=n, m=96, p=3 * n, q=result["q"], mu=result["mu"], bias=result["bias"],
                aperture_nodes=result["aperture_nodes"], source_field_sha256=result["actual_field_sha256"],
                upstream_source_sha256=result["upstream_source_sha256"],
                field_file=target.name, field_sha256=sha256_file(target),
                field_shape=[n, n, 96], field_dtype="float64",
                solver=result["solver"], raw_steps=result["raw_steps"],
                alternative_calls=result["alternative_calls"], nonlinear_calls=result["nonlinear_calls"],
                fresh_map_validation=fresh, mismatch_relative_to_interpolated=result["mismatch_relative_to_interpolated"],
                relative_rms_distance_from_interpolated_114=actual_relative,
                )


def assemble_pair(output_dir, triangle, rows):
    """Compare corrected fields after 4-angle-batch spatial resampling."""
    if [r["n"] for r in rows] != [243, 279]:
        raise ValueError("two completed field records required")
    for row in rows:
        path = Path(output_dir) / f"m96-{row['n']}.npy"
        if sha256_file(path) != row["field_sha256"]:
            raise ValueError(f"field hash mismatch for {path.name}")
    coarse = np.load(Path(output_dir) / "m96-243.npy", allow_pickle=False)
    target = np.load(Path(output_dir) / "m96-279.npy", allow_pickle=False)
    try:
        if coarse.shape != (243, 243, 96) or target.shape != (279, 279, 96):
            raise ValueError("pair fields have unexpected shapes")
        sum_sq = 0.0
        count = 0
        max_abs = 0.0
        for start in range(0, 96, 4):
            stop = min(start + 4, 96)
            batch = resample(coarse[..., start:stop], 279, axis=0)
            batch = resample(batch, 279, axis=1)
            delta = batch.real - target[..., start:stop]
            sum_sq += float(np.sum(delta * delta, dtype=np.float64))
            count += delta.size
            max_abs = max(max_abs, float(np.max(np.abs(delta))))
            del batch, delta
        rms = float(np.sqrt(sum_sq / count))
        target_rms = float(np.sqrt(np.mean(target * target)))
        relative = rms / target_rms
    finally:
        del coarse, target
    return dict(resampler="scipy.signal.resample", angle_batch=4,
                comparison="corrected m96 N243 resampled to N279 versus corrected m96 N279",
                rms=rms, max=max_abs, denominator_rms=target_rms,
                relative_rms=rms / target_rms, triangle_range=triangle,
                triangle_comparison=dict(
                    lower=triangle["lower"], upper=triangle["upper"],
                    pair_relative_rms=relative,
                    within_range=triangle["lower"] <= relative <= triangle["upper"]))


def make_report(source, triangle, rows, status="complete"):
    return dict(format="bressloff-angular-fields-v1",
                model_family="bressloff_orientation_hypercolumn", source_key="bressloff-2001",
                implementation_status="sequential converged M=96 field export",
                public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                calibration_claim_allowed=False, stationary_solve_performed=True,
                stability_claim_allowed=False, source_archive=Path(source).name,
                orientations=96, nonlinear_response_grid="3N", solver="alternative",
                preconditioner="pointwise native-grid (I - mu local diag(slope_native))^-1, chunk=128",
                raw_steps=4, type2_history=6, tolerance=1e-12, status=status,
                rows=rows,
                evidence=["Each row records a fresh full 3N map check immediately before saving the field.",
                          "The archived M=48 field and upstream source hash are retained per row."],
                unresolved_limits=["This is a finite-grid M=96 stationary replay, not a continuum or stability claim.",
                                   "The comparison range is the archived 1.14 triangle bound, not a new uncertainty estimate."],
                next_discriminating_step="Repeat the same hash-checked export at an independently selected angular resolution.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fields", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--triangle-report", type=Path, default=Path("reports/bressloff-angular-pair.json"))
    cli.add_argument("--assemble", action="store_true",
                     help="assemble pair comparison from already saved fields; runs no solver")
    args = cli.parse_args(argv)
    if not args.assemble and args.fields is None:
        cli.error("--fields is required unless --assemble is used")
    triangle = triangle_range(args.triangle_report)
    if args.assemble:
        report = json.loads(args.out.read_text(encoding="utf-8"))
        report.pop("triangle_range", None)
        for row in report.get("rows", []):
            row.pop("triangle_range", None)
            row.pop("triangle_containment", None)
            if "relative_rms_distance_vs_114" in row:
                row["relative_rms_distance_from_interpolated_114"] = row.pop(
                    "relative_rms_distance_vs_114")
        report["pair_comparison"] = assemble_pair(args.output_dir, triangle, report["rows"])
        report["status"] = "complete"
        report["triangle_scope"] = "corrected m96 N243-to-N279 pair only"
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 0
    rows = []
    for n in (243, 279):
        target = args.output_dir / f"m96-{n}.npy"
        result = run_alternative(args.fields, n=n, steps=4, tolerance=1e-12,
                                 max_calls=60, save_path=target)
        if result["fresh_map_validation"]["max"] > 1e-12 or not target.exists():
            raise RuntimeError(f"N={n} failed independent residual/export validation")
        rows.append(field_record(n, result, target))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = make_report(args.fields, triangle, rows, status="partial")
        if len(rows) == 2:
            report["pair_comparison"] = assemble_pair(args.output_dir, triangle, rows)
            report["triangle_scope"] = "corrected m96 N243-to-N279 pair only"
            report["status"] = "complete"
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
