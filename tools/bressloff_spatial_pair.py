"""Warm-started N315 M96 weak-shift eigenpair refinement.

This module deliberately owns only the N315 pair refinement.  It reuses the
validated angular Krylov operator and records no result until independent
physical and response-slope-metric checks pass.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs

import bressloff_angular_krylov as angular_krylov
import bressloff_continuum as continuum
from bressloff_angular_rate import BIAS, MU, Q, SHIFT
from bressloff_rate_budget import differences

N = 315
M = 96
P = 3 * N
ORDER = int(continuum.schedule(Q, N)["nodes"])
WARM_N = 279
TARGET = 1e-11
MAX_SECONDS = 3600.0
REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"missing provenance report: {path.name}")
    return json.loads(path.read_bytes())


def _find_hash(document, keys):
    if isinstance(document, dict):
        for key in keys:
            value = document.get(key)
            if isinstance(value, str) and len(value) == 64:
                return value
        for value in document.values():
            found = _find_hash(value, keys)
            if found:
                return found
    elif isinstance(document, list):
        for value in document:
            found = _find_hash(value, keys)
            if found:
                return found
    return None


def expected_warm_hash(kind):
    if kind == "first":
        report = _read_json(REPO_ROOT / "reports/bressloff-angular-polish.json")
        return report["runs"]["279"]["vector_sha256"]
    if kind == "neighbor":
        report = _read_json(REPO_ROOT / "reports/bressloff-angular-neighbor-fine.json")
        return report["eigenpair"]["vector_sha256"]
    raise ValueError("unknown warm-start kind")


def verify_field_provenance(field_path):
    field_path = Path(field_path)
    result = _read_json(field_path.parent / "result.json")
    expected = _find_hash(result, ("output_sha256",))
    if expected is None or expected != sha256(field_path):
        raise ValueError("N315 field hash does not match spatial_field/result.json")
    return expected


def verify_warm_provenance(warm_path, kind):
    expected = expected_warm_hash(kind)
    actual = sha256(warm_path)
    if actual != expected:
        raise ValueError(f"{kind} warm vector hash does not match its validated report")
    return actual


def centered_fourier_pad(value, target_n):
    """Place a centered Fourier array in a larger centered zero-padded array."""
    value = np.asarray(value)
    if value.ndim != 3 or value.shape[0] != value.shape[1] or target_n < value.shape[0]:
        raise ValueError("expected square 3-D Fourier array and non-decreasing target")
    if (target_n - value.shape[0]) % 2:
        raise ValueError("centered padding requires equal parity")
    result = np.zeros((target_n, target_n, value.shape[2]), dtype=value.dtype)
    start = (target_n - value.shape[0]) // 2
    result[start:start + value.shape[0], start:start + value.shape[1]] = value
    return result


def validate_inputs(field_path, warm_path, target_n=N, orientations=M):
    field = np.load(field_path, allow_pickle=False)
    warm = np.load(warm_path, allow_pickle=False)
    if field.shape != (target_n, target_n, orientations) or field.dtype != np.float64:
        raise ValueError("field must be finite float64 N315 x N315 x M96")
    if warm.shape != (WARM_N, WARM_N, orientations) or warm.dtype != np.float64:
        raise ValueError("warm start must be finite float64 N279 x N279 x M96")
    if not np.isfinite(field).all() or not np.isfinite(warm).all():
        raise ValueError("field and warm start must be finite")
    if target_n == N and orientations == M:
        verify_field_provenance(field_path)
        verify_warm_provenance(warm_path, "first")
    return field, warm


def overlap(a, b):
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    if a.shape != b.shape or not np.any(a) or not np.any(b):
        raise ValueError("overlap requires equal nonzero vectors")
    return float(abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _operator(field, max_seconds):
    # The parent helper's public constants are retained; this process-local
    # registration supplies c.schedule(Q,315) to its WIDER diagonal builder.
    angular_krylov.ORDERS[N] = ORDER
    return angular_krylov.AngularKrylov(field, max_seconds=max_seconds)


def run_first(field_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS):
    field_path, warm_path, output_path, report_path = map(Path, (field_path, warm_path, output_path, report_path))
    field, warm = validate_inputs(field_path, warm_path)
    op = _operator(field, max_seconds)
    seed = centered_fourier_pad(warm, N).reshape(-1)
    seed /= np.linalg.norm(seed)
    size = int(np.prod(op.shape))
    linear = LinearOperator((size, size), matvec=op.apply, dtype=float)
    status, values, vectors = "not_converged", [], []
    started = time.monotonic()
    try:
        values, vectors = eigs(linear, k=1, which="LR", ncv=12, tol=2e-12, maxiter=300, v0=seed)
        status = "converged"
    except ArpackNoConvergence as exc:
        values, vectors = exc.eigenvalues, exc.eigenvectors
        status = "partial_arpack_no_convergence"
    except TimeoutError:
        status = "time_limit"
    row = None
    written = False
    if len(values):
        index = int(np.argmax(values.real))
        value = complex(values[index])
        vector = np.asarray(vectors[:, index].real)
        vector /= np.linalg.norm(vector)
        op.max_seconds = float("inf")
        residual = float(np.linalg.norm(linear @ vector - value * vector))
        row = dict(eigenvalue_two_I_plus_J=[float(value.real), float(value.imag)],
                   shifted_rate=float(value.real - op.identity_shift), eigen_residual=residual,
                   vector_norm=float(np.linalg.norm(vector)), warm_overlap=overlap(vector, seed))
        if status == "converged" and abs(value.imag) < 1e-12 and residual < TARGET:
            vector_shape = op.shape
            del linear, op, seed, vectors, values
            check = angular_krylov.verify_vector(field, vector.reshape(vector_shape), row["shifted_rate"], order=ORDER)
            row["independent_check"] = check
            if max(check["physical_residual"], check["metric_residual"]) < TARGET:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(output_path, vector.reshape(vector_shape), allow_pickle=False)
                row["vector_sha256"] = sha256(output_path)
                written = True
            else:
                status = "failed_independent_residual_check"
        elif status == "converged":
            status = "failed_eigenpair_residual_check"
    report = dict(format="bressloff-spatial-pair-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="N315 M96 warm-started eigenpair refinement",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, stability_claim_allowed=False, status=status,
                  input=dict(file=field_path.name, sha256=sha256(field_path), shape=list(field.shape), dtype="float64"),
                  warm_start=dict(file=warm_path.name, sha256=sha256(warm_path), shape=list(warm.shape), source_n=WARM_N),
                  n=N, m=M, p=P, q=Q, mu=MU, bias=BIAS, shift=list(SHIFT), aperture_nodes=ORDER,
                  response_grid="3N", operator="real Fourier Toeplitz sectors.Field.symbol/multiply; 2I+J",
                  centered_zero_padding=True, target_residual=TARGET, elapsed_seconds=time.monotonic() - started,
                  eigenpair=row, output_written=written,
                  evidence=["Finite float64 field and warm-start shapes were checked.",
                            "The WIDER diagonal uses c.schedule(Q,315).",
                            "Independent physical and response-slope-metric residuals are required before output."],
                  unresolved_limits=["This resolves the targeted warm-start mode, not the full spectrum.",
                                    "No stability, continuum, or calibration claim follows."],
                  next_discriminating_step="Run the neighboring mode with D-metric deflation, then compare same-mode overlaps and 279 intervals.",
                  reproducible_cli=f"python tools/bressloff_spatial_pair.py --first --input Figure38-117/spatial_field/m96-315.npy --warm Figure38-116/angular_polish/tight-279.npy --out Figure38-117/spatial_pair/first-315.npy --report Figure38-117/spatial_pair/first-315.json --max-seconds {max_seconds:g}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def run_neighbor(field_path, saved_path, warm_path, output_path, report_path, max_seconds=MAX_SECONDS):
    field_path, saved_path, warm_path, output_path, report_path = map(Path, (field_path, saved_path, warm_path, output_path, report_path))
    field = np.load(field_path, allow_pickle=False)
    saved = np.load(saved_path, allow_pickle=False)
    warm = np.load(warm_path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError("field must be finite float64 N315 x N315 x M96")
    if saved.shape != (N, N, M) or saved.dtype != np.float64 or not np.isfinite(saved).all():
        raise ValueError("first-mode output must be finite float64 N315 x N315 x M96")
    if warm.shape != (WARM_N, WARM_N, M) or warm.dtype != np.float64 or not np.isfinite(warm).all():
        raise ValueError("neighbor warm start must be finite float64 N279 x N279 x M96")
    verify_field_provenance(field_path)
    verify_warm_provenance(warm_path, "neighbor")
    first_report = _read_json(saved_path.parent / "first-315.json")
    if first_report.get("status") != "converged" or first_report.get("eigenpair", {}).get("vector_sha256") != sha256(saved_path):
        raise ValueError("first-mode output hash does not match first-315.json")
    validate_mode(first_report, 'first', sha256(field_path))
    op = _operator(field, max_seconds)
    saved = saved / np.linalg.norm(saved)
    d_saved = op.multiply(saved).ravel()
    saved_flat = saved.ravel()
    denom = float(np.vdot(d_saved, saved_flat).real)
    if not np.isfinite(denom) or denom <= 0:
        raise ArithmeticError("saved-mode D norm is not positive")
    def apply(value):
        raw = op.apply(value)
        coefficient = float(np.vdot(d_saved, raw).real) / denom
        return raw - coefficient * saved_flat
    size = int(np.prod(op.shape))
    linear = LinearOperator((size, size), matvec=apply, dtype=float)
    seed = centered_fourier_pad(warm, N).reshape(-1)
    seed -= float(np.vdot(d_saved, seed).real) / denom * saved_flat
    seed /= np.linalg.norm(seed)
    status, values, vectors = "not_converged", [], []
    try:
        values, vectors = eigs(linear, k=1, which="LR", ncv=12, tol=2e-12, maxiter=300, v0=seed)
        status = "converged"
    except ArpackNoConvergence as exc:
        values, vectors = exc.eigenvalues, exc.eigenvectors
        status = "partial_arpack_no_convergence"
    except TimeoutError:
        status = "time_limit"
    row = None
    written = False
    if len(values):
        index = int(np.argmax(values.real))
        value = complex(values[index])
        vector = np.asarray(vectors[:, index].real)
        vector -= float(np.vdot(d_saved, vector).real) / denom * saved_flat
        vector /= np.linalg.norm(vector)
        op.max_seconds = float("inf")
        projected = float(np.linalg.norm(linear @ vector - value * vector))
        original = op.apply(vector) - value * vector
        original_residual = float(np.linalg.norm(original))
        orthogonality = abs(float(np.vdot(d_saved, vector).real)) / np.sqrt(denom * float(np.vdot(op.multiply(vector.reshape(op.shape)).ravel(), vector).real))
        row = dict(eigenvalue_two_I_plus_J=[float(value.real), float(value.imag)], shifted_rate=float(value.real - op.identity_shift),
                   projected_residual=projected, deflation_residual=projected,
                   original_full_unprojected_residual=original_residual,
                   original_physical_residual=original_residual,
                   d_weighted_orthogonality=orthogonality, saved_mode_d_norm=denom,
                   warm_overlap=overlap(vector, centered_fourier_pad(warm, N).ravel()))
        if (status == "converged" and abs(value.imag) < 1e-12 and projected < TARGET
                and original_residual < TARGET and orthogonality < 1e-8):
            vector_shape = op.shape
            del linear, op, seed, vectors, values
            check = angular_krylov.verify_vector(field, vector.reshape(vector_shape), row["shifted_rate"], order=ORDER)
            row["independent_check"] = check
            if max(check["physical_residual"], check["metric_residual"]) < TARGET:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(output_path, vector.reshape(vector_shape), allow_pickle=False)
                row["vector_sha256"] = sha256(output_path)
                written = True
            else:
                status = "failed_independent_residual_check"
        elif status == "converged":
            status = "failed_deflated_eigenpair_check"
    report = dict(format="bressloff-spatial-pair-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="N315 M96 neighboring-mode refinement with D deflation",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, stability_claim_allowed=False, status=status,
                  input=dict(file=field_path.name, sha256=sha256(field_path), shape=list(field.shape), dtype="float64"),
                  saved_mode=dict(file=saved_path.name, sha256=sha256(saved_path)),
                  warm_start=dict(file=warm_path.name, sha256=sha256(warm_path), source_n=WARM_N,
                                  centered_zero_padding=True), n=N, m=M, p=P, q=Q, mu=MU,
                  bias=BIAS, shift=list(SHIFT), aperture_nodes=ORDER, response_grid="3N", target_residual=TARGET,
                  deflation_metric="D = retained 3N response slope; real D-inner product", eigenpair=row, output_written=written,
                  evidence=["The verified first mode is removed with the retained response-slope metric.",
                            "Original unprojected and independent physical residuals are checked."],
                  unresolved_limits=["One deflated Ritz solve is not a full spectral certificate.", "No continuum or calibration claim follows."],
                  next_discriminating_step="Assemble the pair and compare each mode with the verified N279 intervals.",
                  reproducible_cli=f"python tools/bressloff_spatial_pair.py --neighbor --input Figure38-117/spatial_field/m96-315.npy --saved Figure38-117/spatial_pair/first-315.npy --warm Figure38-116/angular_neighbor/neighbor-279.npy --out Figure38-117/spatial_pair/neighbor-315.npy --report Figure38-117/spatial_pair/neighbor-315.json --max-seconds {max_seconds:g}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def validate_mode(doc, kind, field_hash, first_hash=None):
    """Check all information needed to compare a retained Ritz vector."""
    if (doc.get("status") != "converged" or not doc.get("output_written") or
            doc.get("input", {}).get("sha256") != field_hash or
            doc.get("warm_start", {}).get("sha256") != expected_warm_hash(kind) or
            doc.get("n") != N or doc.get("m") != M or doc.get("p") != P or
            doc.get("q") != Q or doc.get("mu") != MU or doc.get("bias") != BIAS or
            doc.get("shift") != list(SHIFT) or doc.get("aperture_nodes") != ORDER):
        raise ValueError("unmatched eigenpair metadata")
    if kind == "neighbor" and (not first_hash or
            doc.get("saved_mode", {}).get("sha256") != first_hash):
        raise ValueError("neighbor deflated a different first mode")
    pair = doc.get("eigenpair") or {}
    checks = pair.get("independent_check") or {}
    rate = pair.get("shifted_rate", np.nan)
    eigen = pair.get("eigenvalue_two_I_plus_J", [np.nan, np.nan])
    if not (np.isfinite(rate) and abs(eigen[0]-2-rate) < 1e-14 and abs(eigen[1]) < 1e-12):
        raise ValueError("invalid shift convention")
    residuals = [checks.get("physical_residual"), checks.get("metric_residual"),
                 pair.get("eigen_residual" if kind == "first" else "original_full_unprojected_residual")]
    if not all(x is not None and 0 <= x < TARGET for x in residuals):
        raise ValueError("invalid or excessive residual")


def integration_check(field_path, vector_path, first):
    """Fixed-field spectral enclosure with continuous response and aperture integration."""
    import bressloff_mode_transfer as transfer
    if (sha256(field_path) != first["input"]["sha256"] or
            sha256(vector_path) != first["eigenpair"]["vector_sha256"]):
        raise ValueError("unmatched transfer data")
    reference = _read_json(REPO_ROOT / "reports/bressloff-rate-budget.json")
    old, = [r for r in reference["rows"] if r["n"] == WARM_N]
    if (first["warm_start"]["sha256"] != old["vector_sha256"] or
            reference["shift"] != first["shift"] or reference["mu"] != first["mu"] or
            reference["q"] != first["q"] or reference["bias"] != first["bias"]):
        raise ValueError("reference mismatch")
    transfer.ORDERS[N] = ORDER
    pair = first["eigenpair"]
    result = transfer.assess(np.load(field_path, allow_pickle=False),
                             np.load(vector_path, allow_pickle=False),
                             pair["independent_check"]["metric_residual"])
    result["comparison"] = differences(old["rate"], pair["shifted_rate"],
                                       old["transfer"]["total_radius"], result["transferred_radius"])
    result["reference_radius"] = old["transfer"]["total_radius"]
    return result


def assemble(directory, report_path=None):
    directory = Path(directory).resolve()
    if not (directory / "first-315.json").is_file():
        raise ValueError("first-315.json is required")
    first = json.loads((directory / "first-315.json").read_bytes())
    neighbor_path = directory / "neighbor-315.json"
    neighbor = json.loads(neighbor_path.read_bytes()) if neighbor_path.is_file() else None
    docs = [first] + ([neighbor] if neighbor is not None else [])
    for doc in docs:
        pair = doc.get("eigenpair") or {}
        output = directory / ("first-315.npy" if doc is first else "neighbor-315.npy")
        if doc.get("status") != "converged" or not doc.get("output_written") or not pair.get("vector_sha256"):
            raise ValueError("intermediate report has no verified output")
        if not output.is_file() or sha256(output) != pair["vector_sha256"]:
            raise ValueError("intermediate vector hash does not match its report")
        checks = pair.get("independent_check") or {}
        if max(checks.get("physical_residual", np.inf), checks.get("metric_residual", np.inf)) >= TARGET:
            raise ValueError("intermediate residual exceeds target")
    field_hash = first["input"]["sha256"]
    if neighbor is not None and neighbor["input"]["sha256"] != field_hash:
        raise ValueError("first and neighbor field hashes differ")
    field_path = directory.parent / "spatial_field/m96-315.npy"
    actual = verify_field_provenance(field_path)
    validate_mode(first, "first", actual)
    if neighbor is not None:
        validate_mode(neighbor, "neighbor", actual, first["eigenpair"]["vector_sha256"])
    artifact_root = directory.parent.parent
    ref_first_path = artifact_root / "Figure38-116/angular_polish/tight-279.npy"
    ref_neighbor_path = artifact_root / "Figure38-116/angular_neighbor/neighbor-279.npy"
    if not ref_first_path.is_file() or (neighbor is not None and not ref_neighbor_path.is_file()):
        raise ValueError("required 1.16 warm vectors are unavailable")
    if sha256(ref_first_path) != expected_warm_hash("first"):
        raise ValueError("tight-279 warm vector hash mismatch")
    first_vector = np.load(directory / "first-315.npy", allow_pickle=False)
    first_reference = np.load(ref_first_path, allow_pickle=False)
    overlaps = {"first_279_to_315": overlap(first_vector, centered_fourier_pad(first_reference, N))}
    first_rate = first["eigenpair"]["shifted_rate"]
    polish = _read_json(REPO_ROOT / "reports/bressloff-angular-polish.json")["runs"]["279"]
    first_comparison = differences(polish["rate"], first_rate,
                                   polish["metric_residual"],
                                   first["eigenpair"]["independent_check"]["metric_residual"])
    first_public = dict(first)
    first_public.pop("elapsed_seconds", None)
    first_public.pop("next_discriminating_step", None)
    neighbor_public = None if neighbor is None else dict(neighbor)
    if neighbor_public is not None:
        neighbor_public.pop("elapsed_seconds", None)
        neighbor_public.pop("next_discriminating_step", None)
    result = dict(format="bressloff-spatial-pair-v1", model_family=first["model_family"],
                  source_key=first["source_key"], implementation_status="assembled verified N315 pair",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, status="assembled" if neighbor is not None else "partial_first_only",
                  n=N, m=M, p=P, q=Q, mu=MU, bias=BIAS, shift=list(SHIFT), aperture_nodes=ORDER,
                  first=first_public, neighbor=neighbor_public, overlaps=overlaps,
                  relative_rate_differences={"first_279_to_315": first_comparison},
                  unresolved_limits=["Observed pair is not a full spectral certificate.", "No continuum or calibration claim follows."] if neighbor is not None else
                  ["Neighboring 315 mode is not yet available; pair metrics are intentionally omitted.", "No continuum or calibration claim follows."],
                  reproducible_cli="python tools/bressloff_spatial_pair.py --assemble Figure38-117/spatial_pair --report reports/bressloff-spatial-pair.json")
    if neighbor is not None:
        if sha256(ref_neighbor_path) != expected_warm_hash("neighbor"):
            raise ValueError("neighbor-279 warm vector hash mismatch")
        neighbor_vector = np.load(directory / "neighbor-315.npy", allow_pickle=False)
        neighbor_reference = np.load(ref_neighbor_path, allow_pickle=False)
        overlaps["neighbor_279_to_315"] = overlap(neighbor_vector, centered_fourier_pad(neighbor_reference, N))
        neighbor_rate = neighbor["eigenpair"]["shifted_rate"]
        prior = _read_json(REPO_ROOT / "reports/bressloff-angular-neighbor-fine.json")["eigenpair"]
        result["observed_pair"] = dict(first_rate=first_rate, neighbor_rate=neighbor_rate,
                                        gap=float(first_rate - neighbor_rate))
        result["relative_rate_differences"]["neighbor_279_to_315"] = differences(
            prior["shifted_rate"], neighbor_rate,
            prior["independent_check"]["metric_residual"],
            neighbor["eigenpair"]["independent_check"]["metric_residual"])
        result["neighbor_residuals"] = dict(deflation=neighbor["eigenpair"]["deflation_residual"],
                                             original_physical=neighbor["eigenpair"]["original_physical_residual"],
                                             independent_physical=neighbor["eigenpair"]["independent_check"]["physical_residual"],
                                             independent_metric=neighbor["eigenpair"]["independent_check"]["metric_residual"])
    result["stability_claim_allowed"] = False
    result["continuous_integrals"] = integration_check(field_path, directory / "first-315.npy", first)
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--first", action="store_true")
    group.add_argument("--neighbor", action="store_true")
    group.add_argument("--assemble", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--warm", type=Path)
    parser.add_argument("--saved", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    args = parser.parse_args()
    if args.first:
        if not all((args.input, args.warm, args.out)):
            parser.error("--first requires --input, --warm and --out")
        result = run_first(args.input, args.warm, args.out, args.report, args.max_seconds)
    elif args.neighbor:
        if not all((args.input, args.saved, args.warm, args.out)):
            parser.error("--neighbor requires --input, --saved, --warm and --out")
        result = run_neighbor(args.input, args.saved, args.warm, args.out, args.report, args.max_seconds)
    else:
        result = assemble(args.assemble, args.report)
    print(json.dumps({"status": result["status"]}, indent=2))


if __name__ == "__main__":
    main()
