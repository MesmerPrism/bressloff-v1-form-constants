"""Angular-only M48 to M72 check of the positive unequal Figure 38 fold."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import ifft2, ifftshift
from scipy.signal import resample

import bressloff_connection as cn
from bressloff_emergence import build, star
from bressloff_exchange import coefficients
import bressloff_sectors as sectors
from bressloff_oversample import Padded, b, independent_rhs
from bressloff_orientation_stability import Restricted
from bressloff_sector_probe import probe

RATIOS = (0.679, 0.6794, 0.679739, 0.6800, 0.6805)
PAUSE_DEFAULT = Path("Figure38-121/PAUSE")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pause(marker):
    if marker and Path(marker).exists():
        raise RuntimeError(f"pause marker present: {marker}")


def status(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{key}={value}" for key, value in values.items()) + "\n", encoding="utf-8")


def amplitudes(h, field):
    return h.waves.real @ field.ravel() / field.size


def angular_interpolate(field, m):
    """Periodic angular Fourier resampling; spatial N is deliberately unchanged."""
    if field.ndim != 3 or field.shape[2] == m:
        return field.copy()
    return np.asarray(resample(field, m, axis=2), dtype=float)


def shape_mode(h, field, excess):
    a = Padded(h, 3 * h.n, excess)
    operator_field = sectors.Field(a, field)
    block = Restricted(operator_field, (0.0, 0.0))
    rate, eigen_residual, vector = block.leading()
    probe_result = probe(a, field, (0.0, 0.0), block.ix, block.iy, vector, rate)
    state = ifft2(ifftshift(vector, axes=(0, 1)), axes=(0, 1), norm="forward").real
    state /= np.linalg.norm(state)
    # This is the full retained-space derivative, without the sector projector.
    f, slope = b.response(a.lift(field), h.bias)
    del f
    full_residual = float(np.linalg.norm(a.derivative(state, slope).ravel() - rate * state.ravel()))
    wave_amplitudes = h.waves.real @ state.ravel()
    difference_share = float(2 * np.sum((wave_amplitudes - wave_amplitudes.mean()) ** 2) /
                             (state.size * np.sum(state * state)))
    if eigen_residual >= 1e-9 or full_residual >= 1e-9 or probe_result["finite_difference_residual"] >= 1e-9:
        raise ArithmeticError("shape mode residual failed")
    if difference_share < 0.95:
        raise ArithmeticError("shape mode is not amplitude-difference even mode")
    return {"rate": float(rate), "sign": "positive" if rate > 0 else "negative",
            "eigen_residual": float(eigen_residual),
            "unprojected_eigen_residual": full_residual,
            "finite_difference_residual": float(probe_result["finite_difference_residual"]),
            "difference_share": difference_share}, state.ravel()


def metrics(h, field, excess, previous_mode=None):
    a = Padded(h, 3 * h.n, excess)
    x, y, z = amplitudes(h, field)
    product = x * y * z
    shape, mode = shape_mode(h, field, excess)
    residuals = {}
    for factor in (3, 5):
        padded = Padded(h, factor * h.n, excess)
        residuals[str(factor)] = {"stationary": float(np.max(abs(padded.rhs(field)))),
                                 "independent": float(np.max(abs(independent_rhs(padded, field))))}
    ratio = float(2 * x / (y + z))
    overlap = None if previous_mode is None else float(abs(previous_mode @ mode))
    return {"excess": float(excess), "x": float(x), "y": float(y), "z": float(z),
            "ratio": ratio, "product_magnitude": float(abs(product)),
            "product_phase": float(np.angle(product)),
            "positive_product": bool(product.real > 0 and abs(product.imag) < 1e-10),
            "x_less_than_y_fold_side": bool(x < y),
            "unequal_from_hexagon": bool(abs(ratio - 1) > 1e-3),
            "residuals": residuals, "shape": shape,
            "mode_overlap_previous": overlap}, mode


def read_prior(report_path, prior_dir):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if report.get("format") != "bressloff-fold-refinement-v1":
        raise ValueError("unexpected locked fold refinement report")
    if (report["kernel"], report["bias"], report["orientations"], report["aperture_nodes"]) != ("finite", .01, 48, 96):
        raise ValueError("unexpected M48 baseline")
    rows = {round(float(row["ratio"]), 6): row for row in report["n25_rows"]}
    fields = {}
    for ratio in RATIOS:
        row = rows[round(ratio, 6)]
        path = Path(prior_dir) / row["field"]["path"]
        if sha256(path) != row["field"]["sha256"]:
            raise ValueError(f"locked field hash mismatch: {path.name}")
        field = np.load(path, allow_pickle=False)
        if list(field.shape) != row["field"]["shape"] or field.shape != (25, 25, 48):
            raise ValueError("locked M48 field shape mismatch")
        fields[ratio] = field
    root = report["root_n25"]["metrics"]
    root_path = Path(prior_dir) / report["representatives"][1]["field"]["path"]
    if sha256(root_path) != report["representatives"][1]["field"]["sha256"]:
        raise ValueError("locked root hash mismatch")
    root_field = np.load(root_path, allow_pickle=False)
    if root_field.shape != (25, 25, 48):
        raise ValueError("locked root shape mismatch")
    bracket = report["root_n25"]["bracket"]
    return report, fields, root_field, root, (float(bracket["lower"]), float(bracket["upper"]))


def fixed_q_hexagon(n, m, q, mu):
    """Build M72 with the M48 q and onset, changing no other convention."""
    h = b.Hexagon("even", n, m, kernel="finite", bias=.01)
    h.c["critical_q"] = float(q)
    h.c["critical_mu"] = float(mu)
    h.local, h.diag = build(h.c)
    c = coefficients("even", m, "finite", q=q)
    h.a = c["self_constant"] + h.bias ** 2 * c["self_bias_squared"]
    h.d = c["gap_constant"] + h.bias ** 2 * c["gap_bias_squared"]
    h.eta = h.bias * c["eta_per_bias"]
    h.total = 3 * h.a + 2 * h.d
    waves = [np.exp(1j * (i * 2 * np.pi * np.indices((n, n))[0] / n +
                         j * 2 * np.pi * np.indices((n, n))[1] / n))[:, :, None] * v * np.sqrt(m)
             for i, j, v, _ in star(h.c)]
    h.waves = np.array(waves).reshape(3, -1)
    h.mode = 2 * sum(waves).real
    return h


def correct_target(h, seed, ratio, excess):
    point = cn.arc.Point(seed, float(ratio), 1.0, float(excess))
    return cn.constrained(h, point, np.array([1.0, -ratio]), 0.0)


def fit(rows):
    coeff = np.polyfit([r["ratio"] for r in rows], [r["excess"] for r in rows], 2)
    if coeff[0] <= 0:
        raise ArithmeticError("centered gain fit is not convex")
    return {"coefficients_descending": coeff.tolist(), "vertex_ratio": float(-coeff[1] / (2 * coeff[0]))}


def save_field(work, label, field):
    path = work / f"{label}.npy"
    np.save(path, field, allow_pickle=False)
    return {"path": path.name, "sha256": sha256(path), "shape": list(field.shape)}


def run(args):
    pause(args.pause_marker)
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    status_path = Path(args.status)
    status(status_path, phase="starting", pid=os.getpid(), iterations=0, results="hash-check")
    prior, locked, root48, root_meta, narrow = read_prior(args.prior_report, args.prior_dir)
    h48 = b.Hexagon("even", 25, 48, kernel="finite", bias=.01)
    h72 = b.Hexagon("even", 25, 72, kernel="finite", bias=.01)
    m48_rows, previous = [], None
    for index, ratio in enumerate(RATIOS, 1):
        pause(args.pause_marker)
        row, mode = metrics(h48, locked[ratio], float(prior["n25_rows"][index - 1]["excess"]), previous)
        row.update(ratio_target=ratio, input_kind="locked-N25-M48")
        m48_rows.append(row); previous = mode
        status(status_path, phase="m48-recheck", pid=os.getpid(), iterations=index, results=f"rows={len(m48_rows)}")
    # Correct the locked narrow M48 bracket itself before changing angular M.
    narrow48_rows, narrow48_fields, previous = [], {}, None
    for index, ratio in enumerate(narrow, 1):
        pause(args.pause_marker)
        point = correct_target(h48, root48, ratio, root_meta["excess"])
        row, mode = metrics(h48, point.u, point.e, previous)
        row.update(ratio_target=ratio, input_kind="locked-root-corrected-narrow-M48")
        if not (row["shape"]["rate"] != 0 and row["shape"]["unprojected_eigen_residual"] < abs(row["shape"]["rate"])):
            raise ArithmeticError("M48 narrow endpoint residual is not below rate magnitude")
        narrow48_rows.append(row); narrow48_fields[ratio] = point.u; previous = mode
        status(status_path, phase="m48-narrow", pid=os.getpid(), iterations=index, results=f"rows={len(narrow48_rows)}")
    # The locked root is the M72 initial condition; no M48 state is silently reused.
    m72_fields = {}
    m72_rows, previous = [], None
    for index, ratio in enumerate(RATIOS, 1):
        pause(args.pause_marker)
        seed = angular_interpolate(root48 if ratio == RATIOS[2] else locked[ratio], 72)
        point = correct_target(h72, seed, ratio, root_meta["excess"])
        row, mode = metrics(h72, point.u, point.e, previous)
        row.update(ratio_target=ratio, input_kind="angular-resampled-locked-M48")
        m72_fields[ratio] = point.u; m72_rows.append(row); previous = mode
        status(status_path, phase="m72-sampled", pid=os.getpid(), iterations=index, results=f"rows={len(m72_rows)}")
    narrow72_rows, narrow72_fields, previous = [], {}, None
    for index, ratio in enumerate(narrow, 1):
        pause(args.pause_marker)
        point = correct_target(h72, angular_interpolate(narrow48_fields[ratio], 72), ratio, narrow48_rows[index - 1]["excess"])
        row, mode = metrics(h72, point.u, point.e, previous)
        row.update(ratio_target=ratio, input_kind="narrow-M48-corrected-angular-M72")
        if not (row["shape"]["rate"] != 0 and row["shape"]["unprojected_eigen_residual"] < abs(row["shape"]["rate"])):
            raise ArithmeticError("M72 narrow endpoint residual is not below rate magnitude")
        narrow72_rows.append(row); narrow72_fields[ratio] = point.u; previous = mode
        status(status_path, phase="m72-narrow", pid=os.getpid(), iterations=index, results=f"rows={len(narrow72_rows)}")
    h72_old_q = fixed_q_hexagon(25, 72, h48.c["critical_q"], h48.c["critical_mu"])
    fixed_rows, previous = [], None
    for index, ratio in enumerate(narrow, 1):
        pause(args.pause_marker)
        point = correct_target(h72_old_q, angular_interpolate(narrow48_fields[ratio], 72), ratio, narrow48_rows[index - 1]["excess"])
        row, mode = metrics(h72_old_q, point.u, point.e, previous)
        row.update(ratio_target=ratio, input_kind="M72-fixed-M48-q-mu-control")
        if not (row["shape"]["rate"] != 0 and row["shape"]["unprojected_eigen_residual"] < abs(row["shape"]["rate"])):
            raise ArithmeticError("fixed-q endpoint residual is not below rate magnitude")
        fixed_rows.append(row); previous = mode
        status(status_path, phase="m72-fixed-q-control", pid=os.getpid(), iterations=index, results=f"rows={len(fixed_rows)}")
    if not (m72_rows[0]["shape"]["rate"] < 0 < m72_rows[-1]["shape"]["rate"]):
        raise ArithmeticError("M72 supplied bracket does not straddle the shape zero")
    left = cn.arc.Point(narrow72_fields[narrow[0]], narrow72_rows[0]["x"], narrow72_rows[0]["y"], narrow72_rows[0]["excess"])
    right = cn.arc.Point(narrow72_fields[narrow[1]], narrow72_rows[1]["x"], narrow72_rows[1]["y"], narrow72_rows[1]["excess"])
    history = [{"ratio": narrow[0], "rate": narrow72_rows[0]["shape"]["rate"]}, {"ratio": narrow[1], "rate": narrow72_rows[1]["shape"]["rate"]}]
    for iteration in range(1):
        pause(args.pause_marker)
        ratio = .5 * (left.x / left.y + right.x / right.y)
        point = cn.through(h72, left, right, np.array([1., -ratio]), 0.)
        row, _ = metrics(h72, point.u, point.e)
        history.append({"ratio": ratio, "rate": row["shape"]["rate"]})
        if row["shape"]["rate"] < 0: left = point
        else: right = point
        status(status_path, phase="m72-rebracket", pid=os.getpid(), iterations=iteration + 1, results=f"width={right.x / right.y - left.x / left.y:.9g}")
    root72 = cn.through(h72, left, right, np.array([1., -0.5 * (left.x / left.y + right.x / right.y)]), 0.)
    root72_row, _ = metrics(h72, root72.u, root72.e)
    report = {"format": "bressloff-fold-angular-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001", "implementation_status": "bounded angular-only M48-to-M72 positive unequal fold diagnostic", "public_claim_level": "finite-grid sampled angular refinement; no continuum or stability claim", "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False, "kernel": "finite", "bias": .01, "cell_degrees": 120, "aperture_nodes": 96, "branch_descriptor": "positive X<Y unequal inversion-even fold; distinct from equal hexagon and switched branch", "dimensions": {"m48": {"n": 25, "m": 48, "critical_q": h48.c["critical_q"], "critical_mu": h48.c["critical_mu"]}, "m72": {"n": 25, "m": 72, "critical_q": h72.c["critical_q"], "critical_mu": h72.c["critical_mu"]}, "m72_fixed_old_q": {"n": 25, "m": 72, "critical_q": h72_old_q.c["critical_q"], "critical_mu": h72_old_q.c["critical_mu"]}}, "critical_q_confound": {"m72_minus_m48": h72.c["critical_q"] - h48.c["critical_q"], "description": "M72 recomputes critical_q; the fixed-old-q control isolates this convention change without replacing the main evidence."}, "locked_input": {"report": str(Path(args.prior_report).name), "root_field": {"path": "root-n25.npy", "sha256": sha256(Path(args.prior_dir) / "root-n25.npy"), "shape": list(root48.shape)}, "reported_ratio": root_meta["ratio"], "narrow_bracket": list(narrow)}, "m48_rows": m48_rows, "m72_rows": m72_rows, "m48_narrow_rows": narrow48_rows, "m72_narrow_rows": narrow72_rows, "m72_fixed_old_q_rows": fixed_rows, "m48_gain_fit": fit(m48_rows), "m72_gain_fit": fit(m72_rows), "m72_root": {"metrics": root72_row, "bracket": {"lower": left.x / left.y, "upper": right.x / right.y, "width": right.x / right.y - left.x / left.y, "history": history}, "field": save_field(work, "root-n25-m72", root72.u)}, "representative_fields": [save_field(work, f"sample-{label}-m72", m72_fields[ratio]) for label, ratio in (("lower", RATIOS[0]), ("center", RATIOS[2]), ("upper", RATIOS[-1]))], "narrow_fields": [{"resolution": "N25 M48", "ratio": ratio, "field": save_field(work, f"narrow-{index}-m48", narrow48_fields[ratio])} for index, ratio in enumerate(narrow, 1)] + [{"resolution": "N25 M72", "ratio": ratio, "field": save_field(work, f"narrow-{index}-m72", narrow72_fields[ratio])} for index, ratio in enumerate(narrow, 1)], "limits": ["M72 changes only the angular quadrature dimension; spatial N remains 25.", "The narrow endpoint bracket is inherited from the locked M48 report and independently corrected at both M48 and M72.", "The reported root is a bracket/refinement estimate, not an exact junction or continuum limit.", "The M72 critical-q difference is a possible confound; fixed-old-q control rows are diagnostic only.", "Residuals and mode tracking are sampled at N25 M48 and N25 M72 only; no global branch or stability claim follows."], "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools;' + $env:PYTHONPATH; python tools/bressloff_fold_angular.py --prior-report reports/bressloff-fold-refinement.json --prior-dir Figure38-121/fold_refinement --work-dir Figure38-121/fold_angular --status Figure38-121/fold_angular/status.txt --out reports/bressloff-fold-angular.json --pause-marker Figure38-121/PAUSE"}
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status(status_path, phase="complete", pid=os.getpid(), iterations=len(RATIOS) * 2 + 7, results="m48=5 m72=5 root=1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-report", type=Path, required=True); parser.add_argument("--prior-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True); parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True); parser.add_argument("--pause-marker", type=Path, default=PAUSE_DEFAULT)
    run(parser.parse_args())
