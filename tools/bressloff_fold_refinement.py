"""Bounded two-resolution refinement of the positive unequal inversion-even fold."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import ifft2, ifftshift
from scipy.signal import resample

import bressloff_connection as cn
import bressloff_sectors as sectors
from bressloff_oversample import Padded, b, independent_rhs
from bressloff_orientation_stability import Restricted
from bressloff_sector_probe import probe
import bressloff_odd_onset as odd_onset

RATIOS = (0.679, 0.6794, 0.679739, 0.6800, 0.6805)
JUNCTION_RATIO = 0.679739
PAUSE_DEFAULT = Path("Figure38-121/PAUSE")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pause(marker):
    if marker and Path(marker).exists():
        raise RuntimeError(f"pause marker present: {marker}")


def write_status(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{key}={value}" for key, value in values.items()) + "\n", encoding="utf-8")


def amplitudes(h, field):
    return h.waves.real @ field.ravel() / field.size


def interpolate_field(field, n):
    out = field
    for axis in (0, 1):
        out = resample(out, n, axis=axis)
    return out


def quadratic_vertex(xs, ys):
    coefficients = np.polyfit(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), 2)
    if coefficients[0] <= 0:
        raise ValueError("local gain fit is not convex")
    return {"coefficients_descending": coefficients.tolist(), "vertex_ratio": float(-coefficients[1] / (2 * coefficients[0]))}


def shape_mode(h, field, excess):
    padded = Padded(h, 3 * h.n, excess)
    operator_field = sectors.Field(padded, field)
    block = Restricted(operator_field, (0.0, 0.0))
    rate, eigen_residual, vector = block.leading()
    probe_result = probe(padded, field, (0.0, 0.0), block.ix, block.iy, vector, rate)
    state = ifft2(ifftshift(vector, axes=(0, 1)), axes=(0, 1), norm="forward").real
    wave_amplitudes = h.waves.real @ state.ravel()
    difference_share = float(2 * np.sum((wave_amplitudes - wave_amplitudes.mean()) ** 2) /
                             (state.size * np.sum(state * state)))
    if eigen_residual >= 1e-9 or probe_result["finite_difference_residual"] >= 1e-9:
        raise ArithmeticError("shape mode residual failed")
    if difference_share < 0.95:
        raise ArithmeticError("shape mode is not predominantly amplitude-difference even mode")
    return {"rate": float(rate), "eigen_residual": float(eigen_residual),
            "finite_difference_residual": float(probe_result["finite_difference_residual"]),
            "difference_share": difference_share, "mode": state.ravel() / np.linalg.norm(state)}, state.ravel() / np.linalg.norm(state)


def field_metrics(h, field, excess, mode=None, previous_mode=None):
    a = Padded(h, 3 * h.n, excess)
    x, y, z = amplitudes(h, field)
    product = x * y * z
    shape, current_mode = shape_mode(h, field, excess)
    overlap = None if previous_mode is None else float(abs(previous_mode @ current_mode))
    residuals = {}
    for factor in (3, 5):
        padded = Padded(h, factor * h.n, excess)
        residuals[str(factor)] = {"stationary": float(np.max(abs(padded.rhs(field)))),
                                  "independent": float(np.max(abs(independent_rhs(padded, field))))}
    return ({"excess": float(excess), "x": float(x), "y": float(y), "z": float(z),
             "ratio": float(2 * x / (y + z)), "product_magnitude": float(abs(product)),
             "product_phase": float(np.angle(product)), "positive_product": bool(product.real > 0 and abs(product.imag) < 1e-10),
             "unequal_from_hexagon": bool(abs(2 * x / (y + z) - 1.0) > 1e-3),
             "x_less_than_y_fold_side": bool(x < y), "residuals": residuals, "shape": {k: v for k, v in shape.items() if k != "mode"},
             "mode_overlap_previous": overlap}, current_mode)


def fresh_points(temp, ratios):
    cn.near(temp, 19)
    h19 = b.Hexagon("even", 19, 48)
    archived = cn.load_near(temp, 19)
    path = []
    for field, excess in archived:
        x, y, z = amplitudes(h19, field)
        path.append(cn.arc.Point(field, float(x), float((y + z) / 2), excess))
    base = {float(r): path[22 + cn.RATIOS.index(r)] for r in cn.RATIOS if r in cn.RATIOS}
    left, right = base[0.679], base[0.6805]
    points = []
    for ratio in ratios:
        if ratio == 0.679:
            point = left
        elif ratio == 0.6805:
            point = right
        else:
            point = cn.through(h19, left, right, np.array([1.0, -ratio]), 0.0)
        points.append(point)
    return h19, points


def correct_resolution(h19, points, n, out_dir, status, marker):
    h = b.Hexagon("even", n, 48)
    corrected = []
    previous_mode = None
    for index, point in enumerate(points, 1):
        pause(marker)
        guess = interpolate_field(point.u, n)
        seed = cn.arc.Point(guess, point.x, point.y, point.e)
        ratio = point.x / point.y
        solved = cn.constrained(h, seed, np.array([1.0, -ratio]), 0.0)
        row, mode = field_metrics(h, solved.u, solved.e, previous_mode=previous_mode)
        row.update(ratio_target=float(ratio), input_kind="fresh_near19_through_seed")
        if not (row["positive_product"] and row["unequal_from_hexagon"] and row["x_less_than_y_fold_side"] and row["residuals"]["3"]["independent"] < 5e-10 and row["residuals"]["5"]["independent"] < 5e-10):
            raise ArithmeticError(f"field guard failed at N{n}, ratio {ratio}: {row}")
        path = out_dir / f"positive-fold-ratio-{ratio:.6f}-n{n}.npy"
        np.save(path, solved.u, allow_pickle=False)
        row["field"] = {"path": path.name, "sha256": sha256(path), "shape": list(solved.u.shape)}
        corrected.append(row)
        previous_mode = mode
        write_status(status, phase=f"n{n}_corrected", pid=os.getpid(), iterations=index, results=f"rows={len(corrected)}")
    return h, corrected


def refine_root(h, points, n, marker, status):
    left, right = points[0], points[-1]
    left_row, left_mode = field_metrics(h, left.u, left.e)
    right_row, right_mode = field_metrics(h, right.u, right.e, left_mode)
    if not (left_row["shape"]["rate"] < 0 < right_row["shape"]["rate"]):
        raise ArithmeticError("fold bracket does not straddle zero")
    bracket = [left.x / left.y, right.x / right.y]
    history = [{"ratio": bracket[0], "rate": left_row["shape"]["rate"]}, {"ratio": bracket[1], "rate": right_row["shape"]["rate"]}]
    h19 = h
    for iteration in range(10):
        pause(marker)
        ratio = 0.5 * (bracket[0] + bracket[1])
        point = cn.through(h19, left, right, np.array([1.0, -ratio]), 0.0)
        row, mode = field_metrics(h19, point.u, point.e)
        history.append({"ratio": ratio, "rate": row["shape"]["rate"]})
        write_status(status, phase="n19_bisection", pid=os.getpid(), iterations=iteration + 1, results=f"width={bracket[1] - bracket[0]:.9g}")
        if row["shape"]["rate"] > 0:
            right = point; bracket[1] = ratio
        else:
            left = point; bracket[0] = ratio
    root = 0.5 * (bracket[0] + bracket[1])
    root_point = cn.through(h19, left, right, np.array([1.0, -root]), 0.0)
    root_row, root_mode = field_metrics(h19, root_point.u, root_point.e)
    return root_point, root_row, {"lower": bracket[0], "upper": bracket[1], "width": bracket[1] - bracket[0], "history": history}


def run(args):
    pause(args.pause_marker)
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    status = Path(args.status)
    write_status(status, phase="starting", pid=os.getpid(), iterations=0, results="fresh_near19")
    with tempfile.TemporaryDirectory(prefix="bressloff-fold-refinement-") as temp_name:
        temp = Path(temp_name)
        h19, points = fresh_points(temp, RATIOS)
        h19, n19_rows = correct_resolution(h19, points, 19, work, status, args.pause_marker)
        root19, root19_row, bracket19 = refine_root(h19, points, 19, args.pause_marker, status)
        h25, n25_rows = correct_resolution(h19, points, 25, work, status, args.pause_marker)
        root25, root25_row, bracket25 = refine_root(h25, [cn.arc.Point(interpolate_field(p.u, 25), p.x, p.y, p.e) for p in points], 25, args.pause_marker, status)
    representatives = []
    for label, h, point, row in (("root-n19", h19, root19, root19_row), ("root-n25", h25, root25, root25_row)):
        path = work / f"{label}.npy"; np.save(path, point.u, allow_pickle=False)
        representatives.append({"label": label, "field": {"path": path.name, "sha256": sha256(path), "shape": list(point.u.shape)}, "metrics": row})
    odd_metrics, _ = odd_onset.spectral_row(h25, root25.u, root25.e, args.pause_marker, None)
    gains = [row["excess"] for row in n19_rows]
    ratios = [row["ratio"] for row in n19_rows]
    gain_fit = quadratic_vertex(ratios, gains)
    report = {"format": "bressloff-fold-refinement-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001", "implementation_status": "bounded independent positive unequal inversion-even fold refinement", "public_claim_level": "finite-grid sampled fold diagnostic; no global connection or stability claim", "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False, "kernel": "finite", "bias": 0.01, "orientations": 48, "aperture_nodes": 96, "resolutions": {"n19": "N19 M48", "n25": "N25 M48"}, "branch_descriptor": "positive unequal inversion-even contoured branch; distinct from equal hexagon and switched branch", "documented_fold_ratio": JUNCTION_RATIO, "n19_rows": n19_rows, "n25_rows": n25_rows, "root_n19": {"metrics": root19_row, "bracket": bracket19}, "root_n25": {"metrics": root25_row, "bracket": bracket25}, "representatives": representatives, "local_gain_fit_n19": gain_fit, "odd_sign_check": {"status": "checked_at_n25_root", "sector": "periodic inversion-odd with translation-overlap exclusion", "rates": odd_metrics["rates"], "translation_nulls": odd_metrics["translation_nulls"], "translation_overlap_policy": "modes with translation overlap are excluded", "residuals": odd_metrics["residuals"]}, "limits": ["The N19 zero bracket is refined to below 2e-6 in ratio; N25 is independently corrected and checked at the corresponding bracket.", "The quadratic gain fit is local sampled evidence, not a proof of a continuum minimum.", "Shape eigenmodes are inversion-even amplitude-difference modes at the controlled ratios; no completeness or global stability claim follows.", "The switched branch and equal hexagon are not used as fold states."], "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools;' + $env:PYTHONPATH; python tools/bressloff_fold_refinement.py --work-dir Figure38-121/fold_refinement --status Figure38-121/fold_refinement/status.txt --out reports/bressloff-fold-refinement.json --pause-marker Figure38-121/PAUSE"}
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_status(status, phase="complete", pid=os.getpid(), iterations=len(n19_rows) + len(n25_rows), results=f"n19={len(n19_rows)} n25={len(n25_rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True); parser.add_argument("--status", type=Path, required=True); parser.add_argument("--out", type=Path, required=True); parser.add_argument("--pause-marker", type=Path, default=PAUSE_DEFAULT)
    run(parser.parse_args())
