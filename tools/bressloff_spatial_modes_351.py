"""N351/M96 weak-shift spatial mode refinement using the accepted N315 method."""
import argparse
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs

import bressloff_angular_krylov as angular_krylov
import bressloff_continuum as continuum
import bressloff_mode_transfer as mode_transfer
from bressloff_angular_rate import BIAS, MU, Q, SHIFT
from bressloff_rate_budget import differences
import bressloff_spatial_pair as accepted

N, M, P = 351, 96, 3 * 351
WARM_N = 315
TARGET = 1e-11
MAX_SECONDS = 3600.0
REPO_ROOT = Path(__file__).resolve().parents[1]


def schedule_nodes():
    return int(continuum.schedule(Q, N)["nodes"])


ORDER = schedule_nodes()


def _read(path):
    return json.loads(Path(path).read_bytes())


def sha256(path):
    return accepted.sha256(path)


def centered_fourier_pad(value, target_n):
    value = np.asarray(value)
    if value.ndim != 3 or value.shape[0] != value.shape[1] or target_n < value.shape[0]:
        raise ValueError("expected square 3-D Fourier array and non-decreasing target")
    if (target_n - value.shape[0]) % 2:
        raise ValueError("centered padding requires equal parity")
    result = np.zeros((target_n, target_n, value.shape[2]), dtype=value.dtype)
    start = (target_n - value.shape[0]) // 2
    result[start:start + value.shape[0], start:start + value.shape[1]] = value
    return result


def _field_hash_report(field_path):
    result = Path(field_path).parent / "result.json"
    if not result.is_file():
        raise ValueError("independent field result.json is unavailable")
    document = _read(result)
    completed = document.get("state") == "complete" or (
        "state" not in document and document.get("stationary_solve_performed") is True
        and "fine_residual_diagnostic" in document
    )
    if not completed or document.get("fine_residual_diagnostic_pending"):
        raise ValueError("independent field result is not complete")
    expected = document.get("output_sha256")
    actual = sha256(field_path)
    if expected != actual:
        raise ValueError("N351 field hash does not match spatial_351/result.json")
    return actual


def validate_field(field_path):
    field_path = Path(field_path)
    field = np.load(field_path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("field must be finite float64 N351 x N351 x M96")
    _field_hash_report(field_path)
    return field


def _warm_hash(kind):
    report = _read(REPO_ROOT / "reports/bressloff-spatial-pair.json")
    return report[kind]["eigenpair"]["vector_sha256"]


def validate_warm(warm_path, kind):
    warm = np.load(warm_path, allow_pickle=False)
    if warm.shape != (WARM_N, WARM_N, M) or warm.dtype != np.float64 or not np.isfinite(warm).all():
        raise ValueError("warm start must be finite float64 N315 x N315 x M96")
    if sha256(warm_path) != _warm_hash(kind):
        raise ValueError("warm start does not match the verified N315 report")
    return warm


def _operator(field, max_seconds):
    # Both the wider diagonal and the independent StreamedOperator receive the
    # same explicit aperture order; no inherited default is used.
    angular_krylov.ORDERS[N] = ORDER
    return angular_krylov.AngularKrylov(field, max_seconds=max_seconds)


def _independent(field, vector, rate):
    angular_krylov.ORDERS[N] = ORDER
    return angular_krylov.verify_vector(field, vector, rate, order=ORDER)


def _common(status, field_path, warm_path, row, kind, output_written):
    return dict(format="bressloff-spatial-modes-351-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status=f"N351 M96 {kind} spatial mode refinement",
                public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                calibration_claim_allowed=False, stability_claim_allowed=False, status=status,
                input=dict(file=Path(field_path).name, sha256=sha256(field_path), shape=[N, N, M], dtype="float64"),
                warm_start=dict(file=Path(warm_path).name, sha256=sha256(warm_path), shape=[WARM_N, WARM_N, M], source_n=WARM_N),
                n=N, m=M, p=P, q=Q, mu=MU, bias=BIAS, shift=list(SHIFT), aperture_nodes=ORDER,
                response_grid="3N", operator="real Fourier Toeplitz sectors.Field.symbol/multiply; 2I+J",
                centered_zero_padding=True, target_residual=TARGET, eigenpair=row, output_written=output_written,
                evidence=["The independent N351 field hash and finite shape were checked.",
                          "Both operator construction and verify_vector use c.schedule(Q,351).",
                          "Independent physical and response-slope-metric residuals are required before output."],
                unresolved_limits=["This resolves targeted warm-start modes, not the full spectrum.",
                                   "No stability, continuum, or calibration claim follows."])


def run_first(field_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS):
    field_path, warm_path, output_path, report_path = map(Path, (field_path, warm_path, output_path, report_path))
    field, warm = validate_field(field_path), validate_warm(warm_path, "first")
    op = _operator(field, max_seconds)
    seed = centered_fourier_pad(warm, N).reshape(-1)
    seed /= np.linalg.norm(seed)
    linear = LinearOperator((int(np.prod(op.shape)),) * 2, matvec=op.apply, dtype=float)
    status, values, vectors = "not_converged", [], []
    try:
        values, vectors = eigs(linear, k=1, which="LR", ncv=12, tol=2e-12, v0=seed)
        status = "converged"
    except ArpackNoConvergence as exc:
        values, vectors, status = exc.eigenvalues, exc.eigenvectors, "partial_arpack_no_convergence"
    except TimeoutError:
        pass
    row, written = None, False
    if len(values):
        i = int(np.argmax(values.real)); value = complex(values[i]); vector = np.asarray(vectors[:, i].real); vector /= np.linalg.norm(vector)
        op.max_seconds = float("inf")
        residual = float(np.linalg.norm(linear @ vector - value * vector))
        row = dict(eigenvalue_two_I_plus_J=[float(value.real), float(value.imag)], shifted_rate=float(value.real - op.identity_shift),
                   eigen_residual=residual, vector_norm=float(np.linalg.norm(vector)), warm_overlap=accepted.overlap(vector, seed))
        if status == "converged" and abs(value.imag) < 1e-12 and residual < TARGET:
            check = _independent(field, vector.reshape(op.shape), row["shifted_rate"]); row["independent_check"] = check
            if max(check["physical_residual"], check["metric_residual"]) < TARGET:
                output_path.parent.mkdir(parents=True, exist_ok=True); np.save(output_path, vector.reshape(op.shape), allow_pickle=False)
                row["vector_sha256"] = sha256(output_path); written = True
            else: status = "failed_independent_residual_check"
        elif status == "converged": status = "failed_eigenpair_residual_check"
    report = _common(status, field_path, warm_path, row, "first", written)
    report["reproducible_cli"] = "python tools/bressloff_spatial_modes_351.py --first --input Figure38-118/spatial_351/m96-351.npy --warm Figure38-117/spatial_pair/first-315.npy --out Figure38-118/spatial_modes_351/first-351.npy --report Figure38-118/spatial_modes_351/first-351.json --max-seconds 3600"
    report_path.parent.mkdir(parents=True, exist_ok=True); report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def run_neighbor(field_path, saved_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS,
                 *, first_report_path=None):
    field_path, saved_path, warm_path, output_path, report_path = map(Path, (field_path, saved_path, warm_path, output_path, report_path))
    field, warm = validate_field(field_path), validate_warm(warm_path, "neighbor")
    saved = np.load(saved_path, allow_pickle=False)
    prior = _read(saved_path.parent / "first-351.json" if first_report_path is None else first_report_path)
    if saved.shape != (N, N, M) or saved.dtype != np.float64 or not np.isfinite(saved).all(): raise ValueError("first mode is invalid")
    if prior.get("status") != "converged" or prior.get("eigenpair", {}).get("vector_sha256") != sha256(saved_path): raise ValueError("first mode is not verified")
    op = _operator(field, max_seconds); saved = saved / np.linalg.norm(saved); flat = saved.ravel(); d_saved = op.multiply(saved).ravel(); denom = float(np.vdot(d_saved, flat).real)
    if not np.isfinite(denom) or denom <= 0: raise ArithmeticError("saved-mode D norm is not positive")
    def apply(value):
        raw = op.apply(value)
        return raw - float(np.vdot(d_saved, raw).real) / denom * flat
    linear = LinearOperator((int(np.prod(op.shape)),) * 2, matvec=apply, dtype=float)
    seed = centered_fourier_pad(warm, N).reshape(-1); seed -= float(np.vdot(d_saved, seed).real) / denom * flat; seed /= np.linalg.norm(seed)
    status, values, vectors = "not_converged", [], []
    try:
        values, vectors = eigs(linear, k=1, which="LR", ncv=12, tol=2e-12, v0=seed); status = "converged"
    except ArpackNoConvergence as exc:
        values, vectors, status = exc.eigenvalues, exc.eigenvectors, "partial_arpack_no_convergence"
    except TimeoutError: pass
    row, written = None, False
    if len(values):
        i = int(np.argmax(values.real)); value = complex(values[i]); vector = np.asarray(vectors[:, i].real); vector -= float(np.vdot(d_saved, vector).real) / denom * flat; vector /= np.linalg.norm(vector); op.max_seconds = float("inf")
        projected = float(np.linalg.norm(linear @ vector - value * vector)); original = float(np.linalg.norm(op.apply(vector) - value * vector)); orth = abs(float(np.vdot(d_saved, vector).real)) / np.sqrt(denom * float(np.vdot(op.multiply(vector.reshape(op.shape)).ravel(), vector).real))
        row = dict(eigenvalue_two_I_plus_J=[float(value.real), float(value.imag)], shifted_rate=float(value.real - op.identity_shift), projected_residual=projected, deflation_residual=projected, original_full_unprojected_residual=original, original_physical_residual=original, d_weighted_orthogonality=orth, saved_mode_d_norm=denom, warm_overlap=accepted.overlap(vector, centered_fourier_pad(warm, N).ravel()))
        if status == "converged" and abs(value.imag) < 1e-12 and max(projected, original) < TARGET and orth < 1e-8:
            check = _independent(field, vector.reshape(op.shape), row["shifted_rate"]); row["independent_check"] = check
            if max(check["physical_residual"], check["metric_residual"]) < TARGET:
                output_path.parent.mkdir(parents=True, exist_ok=True); np.save(output_path, vector.reshape(op.shape), allow_pickle=False); row["vector_sha256"] = sha256(output_path); written = True
            else: status = "failed_independent_residual_check"
        elif status == "converged": status = "failed_deflated_eigenpair_check"
    report = _common(status, field_path, warm_path, row, "deflated neighbor", written); report["saved_mode"] = {"file": saved_path.name, "sha256": sha256(saved_path)}; report["deflation_metric"] = "D = retained 3N response slope; real D-inner product"
    report["reproducible_cli"] = "python tools/bressloff_spatial_modes_351.py --neighbor --input Figure38-118/spatial_351/m96-351.npy --saved Figure38-118/spatial_modes_351/first-351.npy --warm Figure38-117/spatial_pair/neighbor-315.npy --out Figure38-118/spatial_modes_351/neighbor-351.npy --report Figure38-118/spatial_modes_351/neighbor-351.json --max-seconds 3600"
    report_path.parent.mkdir(parents=True, exist_ok=True); report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"); return report


def assemble(directory, report_path=None):
    directory = Path(directory); first_path = directory / "first-351.json"
    if not first_path.is_file(): raise ValueError("first-351.json is required")
    first = _read(first_path); neighbor_path = directory / "neighbor-351.json"; neighbor = _read(neighbor_path) if neighbor_path.is_file() else None
    for doc, name in ((first, "first-351.npy"),) + (() if neighbor is None else ((neighbor, "neighbor-351.npy"),)):
        pair = doc.get("eigenpair") or {}
        if doc.get("status") != "converged" or not doc.get("output_written") or not pair.get("vector_sha256") or not (directory / name).is_file() or sha256(directory / name) != pair["vector_sha256"]: raise ValueError("intermediate report has no verified output")
        if max(pair.get("independent_check", {}).get("physical_residual", np.inf), pair.get("independent_check", {}).get("metric_residual", np.inf)) >= TARGET: raise ValueError("intermediate residual exceeds target")
    field_path = directory.parent / "spatial_351" / "m96-351.npy"; field_hash = _field_hash_report(field_path); old = _read(REPO_ROOT / "reports/bressloff-spatial-pair.json")
    for mode, record in (("first", first), ("neighbor", neighbor)):
        if record is None:
            continue
        if (record["input"]["sha256"] != field_hash or record["warm_start"]["sha256"] != _warm_hash(mode)
                or record["aperture_nodes"] != ORDER or record["shift"] != list(SHIFT)):
            raise ValueError("unmatched field, warm vector, shift or quadrature order")
        pair = record["eigenpair"]
        keys = ("eigen_residual",) if mode == "first" else ("projected_residual", "original_full_unprojected_residual")
        if not all(0 <= pair[k] < TARGET for k in keys):
            raise ValueError("failed spectral residual")
        if not all(0 <= pair["independent_check"][k] < TARGET for k in ("physical_residual", "metric_residual")):
            raise ValueError("failed independent residual")
    if neighbor and neighbor["saved_mode"]["sha256"] != first["eigenpair"]["vector_sha256"]:
        raise ValueError("neighbor projection used a different first mode")
    old_first = old["first"]; first_rate = first["eigenpair"]["shifted_rate"]
    result = dict(format="bressloff-spatial-modes-351-v1", model_family=first["model_family"], source_key=first["source_key"], implementation_status="assembled verified N351 spatial modes", public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only", calibration_claim_allowed=False, stability_claim_allowed=False, status="assembled" if neighbor else "partial_first_only", n=N, m=M, p=P, q=Q, mu=MU, bias=BIAS, shift=list(SHIFT), aperture_nodes=ORDER, first=first, neighbor=neighbor, overlaps={"first_315_to_351": accepted.overlap(np.load(directory / "first-351.npy", allow_pickle=False), centered_fourier_pad(np.load(directory.parent.parent / "Figure38-117/spatial_pair/first-315.npy", allow_pickle=False), N))}, relative_rate_differences={"first_315_to_351": differences(old_first["eigenpair"]["shifted_rate"], first_rate, old_first["eigenpair"]["independent_check"]["metric_residual"], first["eigenpair"]["independent_check"]["metric_residual"])}, unresolved_limits=["The observed modes are not a full spectral certificate.", "No continuum, stability, or calibration claim follows."], reproducible_cli="python tools/bressloff_spatial_modes_351.py --assemble Figure38-118/spatial_modes_351 --report reports/bressloff-spatial-modes-351.json")
    if neighbor:
        result["overlaps"]["neighbor_315_to_351"] = accepted.overlap(np.load(directory / "neighbor-351.npy", allow_pickle=False), centered_fourier_pad(np.load(directory.parent.parent / "Figure38-117/spatial_pair/neighbor-315.npy", allow_pickle=False), N))
        result["relative_rate_differences"]["neighbor_315_to_351"] = differences(old["neighbor"]["eigenpair"]["shifted_rate"], neighbor["eigenpair"]["shifted_rate"], old["neighbor"]["eigenpair"]["independent_check"]["metric_residual"], neighbor["eigenpair"]["independent_check"]["metric_residual"])
    result["continuous_integrals"] = mode_transfer.assess(
        np.load(field_path, allow_pickle=False),
        np.load(directory / "first-351.npy", allow_pickle=False),
        first["eigenpair"]["independent_check"]["metric_residual"], order=ORDER)
    result["continuous_integrals"]["comparison_to_n315"] = differences(old_first["eigenpair"]["shifted_rate"], first_rate, old["continuous_integrals"]["transferred_radius"], result["continuous_integrals"]["transferred_radius"])
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True); group.add_argument("--first", action="store_true"); group.add_argument("--neighbor", action="store_true"); group.add_argument("--assemble", type=Path)
    parser.add_argument("--input", type=Path); parser.add_argument("--warm", type=Path); parser.add_argument("--saved", type=Path); parser.add_argument("--out", type=Path); parser.add_argument("--report", type=Path, required=True); parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS); args = parser.parse_args()
    if args.first: result = run_first(args.input, args.warm, args.out, args.report, args.max_seconds)
    elif args.neighbor: result = run_neighbor(args.input, args.saved, args.warm, args.out, args.report, args.max_seconds)
    else: result = assemble(args.assemble, args.report)
    print(json.dumps({"status": result["status"]}, indent=2))


if __name__ == "__main__": main()
