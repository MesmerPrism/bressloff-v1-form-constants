"""Tighten the saved weak oblique eigenvectors at N=243 and N=279.

This is deliberately a thin continuation of the validated signed-Toeplitz
operator in ``bressloff_angular_krylov``.  It never changes the stationary
field and writes vectors/reports only to caller-selected paths.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs

from bressloff_angular_krylov import AngularKrylov, SOURCE_GRID, sha256, verify_vector


def run(field_path, warm_path, output_path, report_path, max_seconds=1200.0):
    field_path, warm_path, output_path, report_path = map(Path, (field_path, warm_path, output_path, report_path))
    digest = sha256(field_path)
    if digest not in SOURCE_GRID:
        raise ValueError("input SHA-256 does not match assigned field")
    field = np.load(field_path, allow_pickle=False)
    warm = np.load(warm_path, allow_pickle=False)
    if warm.shape != field.shape or warm.dtype != np.float64:
        raise ValueError("warm vector shape/dtype does not match field")
    op = AngularKrylov(field, max_seconds=max_seconds)
    size = int(np.prod(op.shape))
    linear = LinearOperator((size, size), matvec=op.apply, dtype=float)
    vector = np.asarray(warm, dtype=float).reshape(-1).copy()
    vector /= np.linalg.norm(vector)
    status = "not_converged"
    values = np.empty(0, dtype=complex)
    vectors = np.empty((size, 0), dtype=float)
    try:
        values, vectors = eigs(linear, k=1, which="LR", ncv=10, tol=2e-13,
                               maxiter=300, v0=vector)
        status = "converged"
    except ArpackNoConvergence as exc:
        values, vectors = exc.eigenvalues, exc.eigenvectors
        status = "partial_arpack_no_convergence"
    except TimeoutError:
        status = "time_limit"
    row = None
    written = False
    if len(values):
        j = int(np.argmax(values.real))
        value = complex(values[j])
        vector = np.asarray(vectors[:, j].real, dtype=float)
        vector /= np.linalg.norm(vector)
        op.max_seconds = float("inf")
        residual = float(np.linalg.norm(linear @ vector - value * vector))
        row = {"eigenvalue_two_I_plus_J": [float(value.real), float(value.imag)],
               "shifted_rate": float(value.real - op.identity_shift),
               "eigen_residual": residual, "vector_norm": float(np.linalg.norm(vector))}
        op.max_seconds = float("inf")
        check = verify_vector(field, vector.reshape(op.shape), row["shifted_rate"])
        row["independent_check"] = check
        if status == "converged" and residual < 5e-11 and max(check["physical_residual"], check["metric_residual"]) < 5e-11:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(output_path, vector.reshape(op.shape), allow_pickle=False)
            row["vector_sha256"] = sha256(output_path)
            written = True
        elif status == "converged":
            status = "failed_tight_residual_check"
    report = {
        "format": "bressloff-angular-polish-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "implementation_status": "tight warm-start oblique rate diagnostic",
        "public_claim_level": "conditional numerical diagnostic", "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False, "stability_claim_allowed": False, "status": status,
        "input": {"file": field_path.name, "sha256": digest, "shape": list(field.shape), "dtype": str(field.dtype)},
        "warm_start": {"file": warm_path.name, "sha256": sha256(warm_path)}, "n": int(field.shape[0]),
        "m": 96, "operator": "real Fourier signed Toeplitz sectors.Field.symbol/multiply; 2I+J",
        "identity_shift": 2.0, "tol": 2e-13, "ncv": 10, "maxiter": 300,
        "eigenpair": row, "output_written": written, "iteration_budget_seconds": max_seconds,
        "evidence": ["Assigned field hash and warm-vector shape were checked.",
                      "Native physical and D-metric residuals were evaluated after ARPACK."],
        "unresolved_limits": ["This resolves the targeted warm-start pair, not the full spectrum.",
                              "No stability, continuum, or calibration claim follows."],
        "next_discriminating_step": "Compare the two independently polished rates after accounting for residual sizes.",
        "reproducible_cli": f"python tools/bressloff_angular_polish.py --field Figure38-115/{field_path.name} --warm Figure38-115/{warm_path.name} --out angular_polish/tight-{field_path.stem.split('-')[-1]}.npy --report angular_polish/polish-{field_path.stem.split('-')[-1]}.json --max-seconds {max_seconds:g}"
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def assemble(directory):
    runs = {}
    for n, suffix in ((243, ""), (279, "-fine")):
        path = Path(directory) / f"polish-{n}.json"
        data = json.loads(path.read_bytes())
        pair = data["eigenpair"]
        prior = json.loads((Path(__file__).resolve().parents[1] / "reports" /
                            f"bressloff-angular-krylov{suffix}.json").read_bytes())
        vector = path.with_name(f"tight-{n}.npy")
        if (data["status"] != "converged" or not data["output_written"]
                or data["n"] != n or data["m"] != 96 or data["identity_shift"] != 2
                or data["warm_start"]["sha256"] != prior["eigenpair"]["vector_sha256"]
                or data["input"]["sha256"] != prior["input"]["sha256"]
                or sha256(vector) != pair["vector_sha256"]):
            raise ValueError(f"unverified N={n} run")
        check = pair["independent_check"]
        for residual in [pair["eigen_residual"], check["physical_residual"], check["metric_residual"]]:
            if not 0 <= residual < 5e-11:
                raise ValueError(f"residual check failed at N={n}")
        runs[str(n)] = dict(rate=pair["shifted_rate"], eigen_residual=pair["eigen_residual"],
                            physical_residual=check["physical_residual"], metric_residual=check["metric_residual"],
                            field_sha256=data["input"]["sha256"], warm_sha256=data["warm_start"]["sha256"],
                            vector_sha256=pair["vector_sha256"], vector=vector.name, report=path.name)
    x, y = (row["rate"] for row in runs.values())
    diff = abs(x-y)
    return dict(format="bressloff-angular-polish-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", calibration_claim_allowed=False, stability_claim_allowed=False,
                implementation_status="tight warm-start oblique rate diagnostic",
                public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                status="both_verified", identity_shift=2., residual_target_absolute=5e-11, runs=runs,
                comparison=dict(absolute_rate_difference=diff, relative_to_N279_percent=100*diff/abs(y),
                                passes_0_1_percent=bool(diff <= .001*abs(y))),
                scope="Targeted oblique rates on frozen fields. No eigenvalue ordering or continuum inference.",
                reproducible_cli="python tools/bressloff_angular_polish.py --assemble Figure38-116/angular_polish --report replay/polish.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assemble", type=Path)
    p.add_argument("--field", type=Path)
    p.add_argument("--warm", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--max-seconds", type=float, default=1200.0)
    a = p.parse_args()
    if a.assemble:
        result = assemble(a.assemble)
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    elif all((a.field, a.warm, a.out)):
        result = run(a.field, a.warm, a.out, a.report, a.max_seconds)
    else:
        p.error("provide --assemble or all of --field, --warm and --out")
    print(result["status"])


if __name__ == "__main__":
    main()
