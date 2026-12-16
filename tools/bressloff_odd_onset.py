"""Independent periodic-inversion odd-onset check on the positive unequal arm."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.signal import resample
from scipy.sparse.linalg import LinearOperator, eigs
import bressloff_connection as cn
import bressloff_positive_extension as pe
from bressloff_oversample import Padded, b, independent_rhs

X_TARGETS = (0.013, 0.014, 0.016, 0.020, 0.025, 0.030, 0.035, 0.040)
PAUSE_DEFAULT = Path("Figure38-120/PAUSE")


def pause(marker):
    if marker and Path(marker).exists():
        raise RuntimeError(f"pause marker present: {marker}")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def control_hash_guard(control, report_path):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    row = next(row for row in report["rows"] if float(row["alpha"]) == 4.0)
    expected = row["field"]["sha256"]
    actual = sha256(control)
    if actual != expected:
        raise ValueError(f"alpha-4 control hash mismatch: {actual} != {expected}")
    return actual


def amplitudes(h, u):
    return h.waves.conj() @ u.ravel() / u.size


def periodic_inversion(v, shape):
    x = np.asarray(v).reshape(shape)
    return np.roll(x[::-1, ::-1], (1, 1), (0, 1))


def periodic_inversion_odd(v, shape):
    x = np.asarray(v).reshape(shape)
    return (x - periodic_inversion(x, shape)) * 0.5


def translations(field):
    n = field.shape[0]
    k = np.rint(np.fft.fftfreq(n) * n)
    uh = fft2(field, axes=(0, 1))
    dx = ifft2(1j * k[:, None, None] * uh, axes=(0, 1)).real.ravel()
    dy = ifft2(1j * k[None, :, None] * uh, axes=(0, 1)).real.ravel()
    raw = np.column_stack((dx, dy))
    q, _ = np.linalg.qr(raw, mode="reduced")
    singular = np.linalg.svd(raw, compute_uv=False)
    return q[:, :2], (float(np.linalg.norm(dx)), float(np.linalg.norm(dy))), raw, singular


def positive_path(temp, targets):
    """Rebuild the positive path exactly from fresh near-19 continuation data."""
    cn.near(temp, 19)
    h19 = b.Hexagon("even", 19, 48)
    path = []
    for u, e in cn.load_near(temp, 19):
        x, y, z = h19.waves.real @ u.ravel() / u.size
        path.append(cn.arc.Point(u, float(x), float((y + z) / 2), e))
    for ratio in pe.RATIOS:
        path.append(cn.through(h19, path[-2], path[-1], np.array([1.0, -ratio]), 0.0))
    points = []
    for target in targets:
        point = cn.through(h19, path[-2], path[-1], np.array([1.0, 0.0]), target)
        points.append(point)
        path.append(point)
    return points


def correct_n25(points, out_dir, pause_marker, status, control_path):
    h25 = b.Hexagon("even", 25, 48)

    def lift(u):
        out = u
        for axis in (0, 1):
            out = resample(out, 25, axis=axis)
        return out

    fields = []
    for i, p in enumerate(points, 1):
        pause(pause_marker)
        status.write_text(f"pid={os.getpid()} phase=correct index={i} iterations={i} results=running\n", encoding="utf-8")
        q = cn.constrained(h25, cn.arc.Point(lift(p.u), p.x, p.y, p.e), np.array([1.0, 0.0]), p.x)
        path = out_dir / f"arm-x-{p.x:.6f}.npy"
        np.save(path, q.u, allow_pickle=False)
        fields.append((f"arm_x_{p.x:.6f}", q.u, float(q.e), path, "generated_n25"))
    control_path = Path(control_path)
    control = np.load(control_path, allow_pickle=False)
    if control.shape != (25, 25, 48) or not np.isfinite(control).all():
        raise ValueError("alpha-4 control has invalid shape or nonfinite values")
    fields.append(("alpha4_control", control, 0.003703196929453915, control_path, "external_alpha4_control"))
    return h25, fields


def spectral_row(h, field, gain, marker, previous_mode=None):
    pause(marker)
    if field.shape != (h.n, h.n, h.m) or not np.isfinite(field).all():
        raise ValueError("invalid field shape or nonfinite field")
    a = Padded(h, 3 * h.n, gain)
    _, slope = b.response(a.lift(field), h.bias)
    t, tnorms, raw_translations, singular = translations(field)
    nulls = [float(np.linalg.norm(a.derivative(raw_translations[:, j].reshape(field.shape), slope))) for j in range(2)]
    if singular[-1] < 1e-8 or max(nulls) >= 1e-9:
        raise ArithmeticError("unresolved translation basis")
    st = np.stack([a.project(a.lift(x.reshape(field.shape)) * slope).ravel() for x in t.T], 1)
    dual = np.linalg.solve(t.T @ st, st.T)

    def project(v):
        y = periodic_inversion_odd(v, field.shape).ravel()
        return periodic_inversion_odd(y - t @ (dual @ y), field.shape).ravel()

    def unshifted(v):
        return a.derivative(v.reshape(field.shape), slope).ravel()

    def shifted_projected(v):
        y = project(v)
        return project(unshifted(y) + 2.0 * y)

    op = LinearOperator((field.size, field.size), matvec=shifted_projected, dtype=float)
    vals, vecs = eigs(op, k=3, which="LR", ncv=24, tol=1e-11, maxiter=180,
                       v0=project(np.random.default_rng(515).normal(size=field.size)))
    if not np.isfinite(vals).all() or float(np.max(np.abs(vals.imag))) > 1e-11:
        raise ArithmeticError("materially complex projected eigenvalue")
    order = np.argsort(vals.real)[::-1]
    shifted_rates = vals[order].real
    rates = shifted_rates - 2.0
    vecs = vecs[:, order].real
    full_unshifted_residuals = [float(np.linalg.norm(unshifted(vecs[:, i]) - rates[i] * vecs[:, i])) for i in range(3)]
    projected_shifted_residuals = [float(np.linalg.norm(shifted_projected(vecs[:, i]) - shifted_rates[i] * vecs[:, i])) for i in range(3)]
    if max(full_unshifted_residuals) >= 1e-9:
        raise ArithmeticError(f"full unprojected residual failure: {full_unshifted_residuals}")
    amps = amplitudes(h, field)
    product = np.prod(amps)
    overlap = None if previous_mode is None else float(abs(previous_mode @ vecs[:, 0]))
    residuals = {}
    for factor in (3, 5):
        pad = Padded(h, factor * h.n, gain)
        residuals[str(factor)] = {"stationary": float(np.max(abs(pad.rhs(field))),), "independent": float(np.max(abs(independent_rhs(pad, field))))}
    return ({"gain": gain, "x": float(amps[0].real), "y": float(amps[1].real), "z": float(amps[2].real),
             "unequal_x_gt_y": bool(amps[0].real > amps[1].real), "product_magnitude": float(abs(product)),
             "product_phase": float(np.angle(product)), "residuals": residuals, "translation_rank": 2,
             "translation_singular_values": [float(x) for x in singular], "translation_nulls": nulls,
             "translation_norms": tnorms, "max_eigenvalue_imaginary_part": float(np.max(np.abs(vals.imag))),
             "rates": rates.tolist(), "full_unprojected_unshifted_residuals": full_unshifted_residuals,
             "projected_shifted_residuals": projected_shifted_residuals, "mode_overlap_previous_checked": previous_mode is not None,
             "mode_overlap_previous": overlap, "periodic_inversion_parity_residual": float(np.linalg.norm(field - periodic_inversion(field, field.shape)))}, vecs[:, 0])


def tracked_crossing(left,right):
    # The overlap at the right endpoint refers to this particular pair.
    overlap = right["mode_overlap_previous"]
    return (overlap is not None and overlap >= .95 and
            left["rates"][0] * right["rates"][0] < 0)


def run(args):
    pause(args.pause_marker)
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    status = Path(args.status); status.parent.mkdir(parents=True, exist_ok=True)
    control = Path(args.control)
    if not control.exists():
        raise FileNotFoundError(control)
    control_hash = control_hash_guard(control, args.control_report)
    status.write_text(f"pid={os.getpid()} phase=near19 iterations=0 results=running\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="bressloff-odd-onset-") as temp_name:
        temp = Path(temp_name)
        points = positive_path(temp, X_TARGETS)
    pause(args.pause_marker)
    h25, fields = correct_n25(points, work, args.pause_marker, status, control)
    rows = []; previous = None
    for i, (label, field, gain, source, source_kind) in enumerate(fields, 1):
        pause(args.pause_marker)
        row, previous = spectral_row(h25, field, gain, args.pause_marker, previous)
        if (not row["unequal_x_gt_y"] or not abs(row["product_phase"]) < 1e-8
                or not row["product_magnitude"] > 1e-12
                or not row["periodic_inversion_parity_residual"] < 1e-10
                or any(not 0 <= v < 1e-12 for group in row["residuals"].values() for v in group.values())):
            raise ArithmeticError("stationary branch controls failed")
        row.update(label=label, input=Path(source).name, source_kind=source_kind, field_hash=sha256(source), field_shape=list(field.shape))
        rows.append(row)
        status.write_text(f"pid={os.getpid()} phase=spectrum index={i} iterations={i} results=rows={len(rows)}\n", encoding="utf-8")
    brackets = []
    for left, right in zip(rows, rows[1:]):
        if tracked_crossing(left,right):
            brackets.append({"left": left["label"], "right": right["label"], "overlap_checked_before_bracket": True, "left_rate": left["rates"][0], "right_rate": right["rates"][0]})
    report = {"format": "bressloff-odd-onset-v2", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
              "implementation_status": "bounded independent N25 positive unequal arm and alpha4 control spectral diagnostic", "public_claim_level": "finite-grid sampled branch diagnostic; no onset, calibration, or stability claim", "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False, "kernel": "finite", "bias": 0.01, "orientations": 48, "grid": "N25 M48", "input_descriptor": "fresh cn.near(temp,19), bressloff_connection.through, positive_extension continuation, periodic inversion", "symmetric_junction_excess": 0.0007097291020370859, "targets_x": list(X_TARGETS), "control": {"path": control.name, "report": args.control_report.as_posix(), "sha256": control_hash, "shape": [25, 25, 48]}, "rows": rows, "brackets": brackets,
              "limits": ["Eight X samples and one alpha4 control do not establish a continuous arm or exact onset.", "The projected eigensolve is not a completeness proof; full unprojected unshifted residuals are reported and guarded below 1e-9.", "3N and 5N residuals are finite-grid controls; The eight new samples use N25 only.", "The inversion center is the periodic grid origin."], "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python tools/bressloff_odd_onset.py --control Figure38-117/positive_match/positive-match-alpha-4.npy --work-dir Figure38-120/odd_onset --status Figure38-120/odd_onset/status.txt --out reports/bressloff-odd-onset.json --pause-marker Figure38-120/PAUSE"}
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"pid={os.getpid()} phase=complete iterations={len(rows)} results=rows={len(rows)} brackets={len(brackets)}\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--control", type=Path, default=Path("Figure38-117/positive_match/positive-match-alpha-4.npy")); p.add_argument("--control-report", type=Path, default=Path("reports/bressloff-positive-match.json"))
    p.add_argument("--work-dir", type=Path, required=True); p.add_argument("--status", type=Path, required=True); p.add_argument("--out", type=Path, required=True); p.add_argument("--pause-marker", type=Path, default=PAUSE_DEFAULT)
    run(p.parse_args())
