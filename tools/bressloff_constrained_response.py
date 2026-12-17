"""Online and replayable Figure 38 1.25 constrained-response study.

The study root contains Figure38-connection and Figure38-125.  --online solves
once and stores the three arrays below Figure38-125; --replay never solves and
recomputes all measurements from those arrays and the original source fields.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

FORMAT = "bressloff-constrained-response-v2"
SOURCE_DIGESTS = {
    45: "af71a8148a555bd56afdac284a2f36f3aa0d949ea7c5a30f9fa699d7629ceb17",
    99: "aa102bb0cfc09daa56da4249d367b0e9d48675a66ad5e050e9b4f68e949804b2",
}
ARRAY_NAMES = {45: "linear-45.npy", 99: "linear-99.npy", "projected": "projected-99.npy"}
PAUSE_NAMES = ("Figure38-123/PAUSE", "Figure38-124/PAUSE", "Figure38-125/PAUSE")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def even(value):
    return .5 * (value + np.roll(value[::-1, ::-1], (1, 1), axis=(0, 1)))


def pause_check(root):
    found = [name for name in PAUSE_NAMES if (Path(root) / name).exists()]
    if found:
        raise RuntimeError("PAUSE sentinel present: " + ", ".join(found))


def xq(n, m=48):
    return float(1.0 / np.sqrt(2.0 * n * n * m))


def raw_q(h):
    """Return the unprojected native forcing mode used by diagnostics."""
    q = h.waves.real[0].copy()
    return q / np.linalg.norm(q)


def relative_change(value, reference):
    return float((value - reference) / abs(value))


def with_identity_complement(original, projected, transformed):
    """Return transformed P-component plus the untouched (I-P) component."""
    return transformed + original - projected


def array_record(path, root):
    path = Path(path)
    array = np.load(path, allow_pickle=False)
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256(path),
            "shape": list(array.shape), "dtype": str(array.dtype),
            "finite": bool(np.isfinite(array).all())}


def validated_array(path, root, expected_shape):
    row = array_record(path, root)
    if row["shape"] != list(expected_shape) or row["dtype"] != "float64" or not row["finite"]:
        raise ValueError(f"invalid array metadata: {row['path']}")
    return np.load(path, allow_pickle=False)


def source_record(path, root, n):
    if not Path(path).exists():
        raise ValueError(f"missing source at N{n}")
    row = array_record(path, root)
    if row["sha256"] != SOURCE_DIGESTS[n] or row["shape"] != [n, n, 48] or row["dtype"] != "float64" or not row["finite"]:
        raise ValueError(f"invalid source provenance N{n}")
    return row


def load_backend(repo_tools):
    sys.path.insert(0, str(Path(repo_tools).resolve()))
    import bressloff_oversample as ov
    return ov


def linear_solve(ov, h, source, excess=.06):
    a = ov.Padded(h, 5 * h.n, excess)
    _, slope = ov.b.response(a.lift(source), h.bias)
    q = even(h.waves.real[0].reshape(source.shape)).ravel()
    q /= np.linalg.norm(q)
    def action(value):
        image = a.mu * a.native(slope * a.lift(even(value.reshape(source.shape))))
        return even(image).ravel() - value
    jac = LinearOperator((source.size, source.size), matvec=action, dtype=float)
    pre = ov.b.Solver(h).preconditioner(a.mu, slope)
    delta, status = gmres(jac, q, M=pre, rtol=2e-9, atol=1e-12, restart=110, maxiter=10)
    if status:
        raise RuntimeError(f"linear GMRES status {status}")
    return even(delta.reshape(source.shape)), q, action


def projected_nonlinear(ov, h, source, linear, excess=.06):
    a = ov.Padded(h, 5 * h.n, excess)
    q = h.waves.real[0].copy(); q /= np.linalg.norm(q)
    x0 = float(h.waves.real[0] @ source.ravel() / source.size)
    xv = float(h.waves.real[0] @ linear.ravel() / source.size)
    if not xv < 0:
        raise ValueError("linear seed has the wrong X susceptibility sign")
    def project(value):
        value = even(value.reshape(source.shape)).ravel()
        return value - q * np.dot(q, value)
    field = even(source - linear * (x0 / xv))
    field -= (q * np.dot(q, field.ravel())).reshape(field.shape)
    solver = ov.b.Solver(h)
    history = []
    for iteration in range(13):
        f, slope = ov.b.response(a.lift(field), h.bias)
        F = a.mu * a.native(f) - field
        pf = project(F)
        lam = float(np.dot(F.ravel(), q))
        history.append({"iteration": iteration, "projected_residual_max": float(np.max(abs(pf))), "lambda": lam})
        if np.max(abs(pf)) < 1e-13:
            return field, history
        base_pre = solver.preconditioner(a.mu, slope)
        def op(original):
            value = project(original)
            jvalue = a.mu * a.native(slope * a.lift(value.reshape(field.shape))).ravel() - value
            pv = project(-jvalue)
            return with_identity_complement(original, value, pv)
        def pre(original):
            value = project(original)
            pv = project(base_pre.matvec(value))
            return with_identity_complement(original, value, pv)
        delta, status = gmres(LinearOperator((field.size,)*2, matvec=op, dtype=float), pf,
                              M=LinearOperator((field.size,)*2, matvec=pre, dtype=float),
                              rtol=2e-9, atol=1e-12, restart=110, maxiter=10)
        if status:
            raise RuntimeError(f"projected Newton GMRES status {status}")
        field = even(field + delta.reshape(field.shape))
        field -= (q * np.dot(q, field.ravel())).reshape(field.shape)
    raise RuntimeError("projected nonlinear solve did not converge")


def linear_measurements(ov, h, source, vector, q, excess=.06):
    rows = []
    for p in (5 * h.n, 7 * h.n):
        a = ov.Padded(h, p, excess)
        _, slope = ov.b.response(a.lift(source), h.bias)
        action = a.mu * a.native(slope * a.lift(vector)).ravel() - vector.ravel()
        row = {"grid": p, "baseline_residual_max": float(np.max(abs(a.rhs(source)))),
               "relative_DF_action_residual": float(np.linalg.norm(action-q.ravel()) / np.linalg.norm(q))}
        for factor in (1e-6, 5e-7):
            eps = factor / max(1.0, float(np.max(abs(vector))))
            fd = ((a.rhs(source + eps*vector) - a.rhs(source - eps*vector))/(2*eps)).ravel()
            row[f"fd_{factor:g}"] = float(np.linalg.norm(fd-q.ravel()) / np.linalg.norm(q))
            row[f"fd_dot_q_{factor:g}"] = float(np.dot(fd, q.ravel()) / np.linalg.norm(q))
        rows.append(row)
    return rows


def nonlinear_measurements(ov, h, source, field, excess=.06):
    q = h.waves.real[0].copy(); q /= np.linalg.norm(q)
    rows = []
    for p in (5*h.n, 7*h.n):
        a = ov.Padded(h, p, excess)
        f = a.rhs(field) if p == 5*h.n else ov.independent_rhs(a, field)
        lam = float(np.dot(f.ravel(), q.ravel()))
        rows.append({"grid": p, "lambda": lam, "lambda_X": lam*xq(h.n),
                     "forced_residual_max": float(np.max(abs(f.ravel()-lam*q.ravel()))),
                     "unforced_full_residual_max": float(np.max(abs(f)))})
    return rows


def verify_measurements(linear_rows, nonlinear_rows, field, source, h):
    if any(row["relative_DF_action_residual"] >= 1e-8 for row in linear_rows):
        raise ValueError("linear action residual threshold failed")
    if any(max(row["fd_1e-06"], row["fd_5e-07"]) >= 1e-6 or
           min(row["fd_dot_q_1e-06"], row["fd_dot_q_5e-07"]) <= 0 for row in linear_rows):
        raise ValueError("linear finite-difference sign or threshold failed")
    if any(row["forced_residual_max"] >= 1e-12 for row in nonlinear_rows):
        raise ValueError("nonlinear forced residual threshold failed")
    x, y, z = h.waves.real @ field.ravel() / field.size
    inversion = np.linalg.norm(field-even(field))/np.linalg.norm(field)
    motion = np.linalg.norm(field-source)/np.linalg.norm(source)
    if abs(x) >= 1e-12 or min(y, z) <= .15 or inversion >= 1e-12 or motion >= .02:
        raise ValueError("nonlinear field guard failed")
    return {"X": float(x), "Y": float(y), "Z": float(z), "abs_X": float(abs(x)),
            "inversion_error": float(inversion), "relative_motion": float(motion),
            "mode_rms_10_orientation": float(h_mode_rms(field))}


def h_mode_rms(field):
    z = np.fft.fft(field.mean(axis=1), axis=0)[1] / field.shape[0]
    return float(np.sqrt(np.mean(abs(z)**2)))


def run(study_root, out, repo_tools, online):
    root, out = Path(study_root), Path(out)
    package = root / "Figure38-125" / "constrained_response"
    pause_check(root)
    targets = [package / ARRAY_NAMES[45], package / ARRAY_NAMES[99], package / ARRAY_NAMES["projected"]]
    if online and any(path.exists() for path in targets):
        raise FileExistsError("--online refuses to overwrite an existing solution array")
    if online:
        package.mkdir(parents=True, exist_ok=True)
    ov = load_backend(repo_tools)
    sources, vectors, linear_data = {}, {}, {}
    for n in (45, 99):
        path = root / "Figure38-connection" / f"forward-{n}-8.npy"
        pause_check(root)
        source_row = source_record(path, root, n)
        sources[n] = np.load(path, allow_pickle=False)
        h = ov.b.Hexagon("even", n, 48)
        amps = h.waves.real @ sources[n].ravel() / sources[n].size
        if min(amps) <= 0 or amps[0] / amps[1] >= .02:
            raise ValueError(f"source branch guard failed at N{n}")
        if online:
            vectors[n], _, _ = linear_solve(ov, h, sources[n])
            np.save(package / ARRAY_NAMES[n], vectors[n].ravel(), allow_pickle=False)
        else:
            vectors[n] = validated_array(package / ARRAY_NAMES[n], root, (n*n*48,)).reshape(sources[n].shape)
        # The linear solve may use its even-projected right-hand side.  Both
        # online and replay diagnostics must instead use this raw native mode.
        q = raw_q(h)
        vector_inversion = float(np.linalg.norm(vectors[n]-even(vectors[n])) / np.linalg.norm(vectors[n]))
        x_vector = float(h.waves.real[0] @ vectors[n].ravel() / sources[n].size)
        q_norm_error = abs(float(h.waves.real[0] @ q / sources[n].size)-xq(n))/xq(n)
        if not np.isfinite(x_vector) or x_vector >= 0 or vector_inversion >= 1e-12 or q_norm_error >= 1e-12:
            raise ValueError(f"linear solution guard failed at N{n}")
        pause_check(root)
        linear_data[n] = {"source": source_row,
                          "source_branch": {"X": float(amps[0]), "Y": float(amps[1]), "Z": float(amps[2]), "X_over_Y": float(amps[0]/amps[1])},
                          "vector": array_record(package / ARRAY_NAMES[n], root),
                          "X_of_q": xq(n), "normalization_error": q_norm_error,
                          "dX_dlambda": x_vector, "inversion_error": vector_inversion,
                          "action_checks": linear_measurements(ov, h, sources[n], vectors[n], q)}
        linear_data[n]["d_lambda_X_dX"] = xq(n) / x_vector
        response_amps = h.waves.real @ vectors[n].ravel() / sources[n].size
        linear_data[n]["dY_dlambda"] = float(response_amps[1])
        linear_data[n]["dZ_dlambda"] = float(response_amps[2])
    if linear_data[45]["d_lambda_X_dX"] == 0 or linear_data[99]["d_lambda_X_dX"] == 0:
        raise ValueError("degenerate projected susceptibility")
    h = ov.b.Hexagon("even", 99, 48)
    if online:
        pause_check(root)
        vectors["projected"], history = projected_nonlinear(ov, h, sources[99], vectors[99])
        np.save(package / ARRAY_NAMES["projected"], vectors["projected"], allow_pickle=False)
    else:
        vectors["projected"] = validated_array(package / ARRAY_NAMES["projected"], root, (99, 99, 48))
        history = []
    pause_check(root)
    nonlinear_rows = nonlinear_measurements(ov, h, sources[99], vectors["projected"])
    for n in (45, 99):
        checks = linear_data[n]["action_checks"]
        if any(row["baseline_residual_max"] >= 1e-12 or row["relative_DF_action_residual"] >= 1e-8 for row in checks):
            raise ValueError(f"linear action residual threshold failed at N{n}")
        if any(max(row["fd_1e-06"], row["fd_5e-07"]) >= 1e-6 or
               min(row["fd_dot_q_1e-06"], row["fd_dot_q_5e-07"]) <= 0 for row in checks):
            raise ValueError(f"linear finite-difference sign or threshold failed at N{n}")
    field = verify_measurements(linear_data[99]["action_checks"], nonlinear_rows, vectors["projected"], sources[99], h)
    x0 = float(h.waves.real[0] @ sources[99].ravel() / sources[99].size)
    forecast = -x0 * linear_data[99]["d_lambda_X_dX"]
    realized = nonlinear_rows[0]["lambda_X"]
    result = {"format": FORMAT, "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
              "reproducible_cli": ("python tools/bressloff_constrained_response.py "
                                   "--study-root . --repo-tools tools "
                                   "--out reports/bressloff-constrained-response.json --replay"),
              "excess_gain": 0.06, "bias": h.bias, "orientations": h.m,
              "critical_q": float(h.c["critical_q"]), "mu": 1.06 * float(h.c["critical_mu"]),
              "rights_status": "generated summary metrics only", "implementation_status": "online solve or replay through one measurement pipeline",
              "public_claim_level": "finite-grid local constrained diagnostic; no global inference",
              "stability_claim_allowed": False, "calibration_claim_allowed": False, "branch_claim_allowed": False,
              "signed_convention": {"F": "ov.Padded.rhs", "J": "DF=ov.Padded.derivative", "forcing": "F=lambda*q", "external_input": "-lambda*q", "lambda_X": "lambda*X(q)"},
              "online": online, "sources": {str(n): linear_data[n]["source"] for n in (45,99)},
              "vectors": {str(n): linear_data[n]["vector"] for n in (45,99)} | {"projected": array_record(package/ARRAY_NAMES["projected"], root)},
              "linear": linear_data, "nonlinear_N99": {"checks": nonlinear_rows, "field": field, "history": history},
              "forecasts_by_grid": {str(n): -linear_data[n]["source_branch"]["X"] * linear_data[n]["d_lambda_X_dX"] for n in (45,99)},
              "cross_grid": {"signed_change_N99_minus_N45": linear_data[99]["d_lambda_X_dX"]-linear_data[45]["d_lambda_X_dX"],
                             "absolute_change_magnitude_N99_vs_N45": abs(linear_data[99]["d_lambda_X_dX"]-linear_data[45]["d_lambda_X_dX"]),
                             "relative_change_on_N99": relative_change(linear_data[99]["d_lambda_X_dX"], linear_data[45]["d_lambda_X_dX"])},
              "forecast": {"lambda_X_at_X_zero_N99": forecast, "realized_lambda_X_5N": realized,
                           "signed_prediction_error": realized-forecast,
                           "absolute_prediction_error": abs(realized-forecast),
                           "relative_prediction_error_on_actual": (realized-forecast)/abs(realized)},
              "limitations": ["Local +6% finite-grid diagnostic only; no stability or global branch inference."]}
    forecast_by_grid = result["forecasts_by_grid"]
    result["cross_grid"]["absolute_forecast_change"] = abs(forecast_by_grid["99"] - forecast_by_grid["45"])
    result["cross_grid"]["relative_forecast_change_on_N99"] = abs(
        relative_change(forecast_by_grid["99"], forecast_by_grid["45"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repo-tools", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--online", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(run(args.study_root, args.out, args.repo_tools, args.online), indent=2))


if __name__ == "__main__":
    main()
