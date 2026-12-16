"""Corrected Figure 38 junction angular diagnostic (generated fields only)."""

import argparse
import hashlib
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.signal import resample

import bressloff_connection as cn
import bressloff_fold_angular as fa
import bressloff_hexagon_junction as j
from bressloff_oversample import Padded, b, independent_rhs
from bressloff_sectors import Field

RATIOS = (0.9975, 1.0025)
JUNCTION = 0.0007097290827631816
TARGET_AMPLITUDE = (0.01, 0.015)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def portable(path, shape, display=None):
    text = Path(path).as_posix()
    if display is not None:
        text = display
    elif "Figure38-122/" in text:
        text = "Figure38-122/" + text.rsplit("Figure38-122/", 1)[1]
    record = {"path": text, "sha256": sha256(path)}
    if shape is not None:
        record.update({"shape": list(shape), "dtype": "float64"})
    return record


def interpolate_angular(u, m):
    """Resample only the angular axis; preserve real-space parity."""
    return resample(np.asarray(u, dtype=float), m, axis=2)


def physical_parity(u):
    return float(b.relative(u, b.even(u)))


def centered_fourier_parity(u):
    coeff = np.fft.fftshift(np.fft.fftn(u, axes=(0, 1), norm="ortho"), axes=(0, 1))
    reflected = coeff[::-1, ::-1, :]
    return float(np.linalg.norm(coeff - reflected) / max(np.linalg.norm(coeff), 1e-300))


def stationary(h, u, excess):
    a = Padded(h, 3 * h.n, excess)
    x, y, z = h.waves.real @ u.ravel() / u.size
    return {
        "x": float(x), "y": float(y), "z": float(z),
        "product": float(x * y * z), "ratio": float(2 * x / (y + z)),
        "residual_3n": float(np.max(abs(a.rhs(u)))),
        "residual_5n": float(np.max(abs(independent_rhs(Padded(h, 5 * h.n, excess), u)))),
        "physical_parity": physical_parity(u),
        "fourier_centered_parity": centered_fourier_parity(u),
    }


def require_genuine(metrics, expected_ratio=1.0):
    vals = [metrics[k] for k in ("x", "y", "z")]
    if not all(np.isfinite(v) for v in metrics.values()):
        raise ValueError("nonfinite solution")
    if not all(TARGET_AMPLITUDE[0] <= abs(v) <= TARGET_AMPLITUDE[1] for v in vals):
        raise ValueError(f"trivial or out-of-range amplitudes: {vals}")
    if abs(metrics["ratio"] - expected_ratio) > 1e-7:
        raise ValueError(f"unequal ratio constraint failed: {metrics['ratio']} != {expected_ratio}")
    if metrics["product"] <= 0:
        raise ValueError("positive-product check failed")
    if metrics["residual_3n"] >= 1e-12 or metrics["residual_5n"] >= 1e-12:
        raise ValueError("stationary residual exceeds 1e-12")
    if metrics["physical_parity"] >= 1e-11 or metrics["fourier_centered_parity"] >= 1e-11:
        raise ValueError("parity check exceeds 1e-11")


def five_n_eigen_checks(h, u, excess):
    a = Padded(h, 3 * h.n, excess)
    rows, vecs = j.eigenpairs(Field(a, u), True, 4)
    f5 = b.response(Padded(h, 5 * h.n, excess).lift(u), h.bias)[1]
    residuals = []
    for row, vec in zip(rows[:2], vecs.T[:2]):
        coeff = vec.reshape(u.shape)
        x = np.fft.ifft2(np.fft.ifftshift(coeff, axes=(0, 1)), axes=(0, 1), norm="ortho").real
        a5 = Padded(h, 5 * h.n, excess)
        residuals.append(float(np.linalg.norm(a5.derivative(x, f5) - row["rate"] * x) / np.linalg.norm(x)))
    result = {"shape_rates": [float(r["rate"]) for r in rows[:2]],
            "shape_rate_split": float(abs(rows[0]["rate"] - rows[1]["rate"])),
            "five_n_eigen_residuals": residuals,
            "five_n_eigen_residual_max": max(residuals)}
    if result["five_n_eigen_residual_max"] >= 1e-11:
        raise ValueError("5N eigen residual exceeds 1e-11")
    return result


def signed_reference_check(h, label, excess):
    u, _, _ = j.corrected_equal(h, excess)
    check = five_n_eigen_checks(h, u, excess)
    shape_rates = check["shape_rates"]
    metrics = stationary(h, u, excess)
    require_genuine(metrics)
    return {"label": label, "excess": excess, "shape_rates": shape_rates,
            "shape_rate_sign": [int(np.sign(rate)) for rate in shape_rates],
            "stationary": metrics,
            "five_n_eigen_residual_max": check["five_n_eigen_residual_max"]}


def make_case(h, seed, excess, ratio, label, work, control):
    point = cn.point(h, seed, excess)
    solved = cn.constrained(h, point, np.array([1.0, -ratio]), 0.0)
    u = np.asarray(solved.u, dtype=float)
    metrics = stationary(h, u, float(solved.e))
    require_genuine(metrics, ratio)
    checks = five_n_eigen_checks(h, u, float(solved.e))
    name = f"angular-{label}-r{ratio:g}-n{h.n}-m{h.m}.npy"
    path = work / name
    np.save(path, u, allow_pickle=False)
    return {"label": label, "n": h.n, "m": h.m, "ratio_target": ratio,
            "excess": float(solved.e), "stationary": metrics, "eigen": checks,
            "field": portable(path, u.shape, f"Figure38-122/junction_angular/{name}"), "input_branch": control}


def input_record(path, shape=None, display=None):
    arr = np.load(path, allow_pickle=False) if Path(path).suffix == ".npy" else None
    return portable(path, arr.shape if arr is not None else shape, display)


def run(args):
    source = Path(args.source)
    data_root = Path(args.data_root)
    work = Path(args.work)
    out = Path(args.out)
    pause = Path(args.pause) if args.pause else data_root.parent / "PAUSE"
    work.mkdir(parents=True, exist_ok=True)
    if pause.exists():
        raise RuntimeError(f"stop marker present: {pause}")
    prior = json.loads(source.read_text(encoding="utf-8"))
    if (prior["model_family"], prior["kernel"], prior["kind"]) != (
            "bressloff_orientation_hypercolumn", "finite", "even"):
        raise ValueError("unexpected hexagon model")
    controls = {}
    for ratio, filename in ((RATIOS[0], "branch-r0.9975-n25.npy"), (RATIOS[1], "branch-r1.0025-n25.npy")):
        path = data_root / filename
        if not path.is_file() or sha256(path) != next(
                row["field"]["sha256"] for row in prior["branches"]
                if row.get("n") == 25 and abs(row["ratio"] - ratio) < 1e-12):
            raise ValueError(f"verified branch control missing or changed: {path}")
        controls[str(ratio)] = {"field": input_record(
            path, display=f"Figure38-122/hexagon_junction/{filename}"),
            "array_used_as_control": True,
            "source_row_excess": next(row["excess"] for row in prior["branches"]
                                      if row.get("n") == 25 and abs(row["ratio"] - ratio) < 1e-12)}

    rows = []
    models = [
        (48, "m48", b.Hexagon("even", 25, 48, kernel="finite", bias=.01)),
        (72, "m72", b.Hexagon("even", 25, 72, kernel="finite", bias=.01)),
        (72, "m72-fixed", fa.fixed_q_hexagon(25, 72,
                                               b.Hexagon("even", 25, 48, kernel="finite", bias=.01).c["critical_q"],
                                               b.Hexagon("even", 25, 48, kernel="finite", bias=.01).c["critical_mu"])),
    ]
    signed = []
    for m, label, h in models:
        if pause.exists():
            raise RuntimeError(f"stop marker present: {pause}")
        for step in (-1, 1):
            signed.append(signed_reference_check(h, label, JUNCTION + step * 1e-8))
        for ratio in RATIOS:
            control = controls[str(ratio)]
            filename = "branch-r0.9975-n25.npy" if ratio < 1 else "branch-r1.0025-n25.npy"
            seed = interpolate_angular(np.load(data_root / filename, allow_pickle=False), m)
            excess = float(control["source_row_excess"])
            result = make_case(h, seed, excess, ratio, label, work, control)
            rows.append(result)

    if [v["shape_rate_sign"] for v in signed] != [[-1, -1], [1, 1]] * 3:
        raise ArithmeticError("shape pair did not bracket zero in every convention")
    bracket = {"reference_excess": JUNCTION,
               "minus_1e-8": JUNCTION - 1e-8, "plus_1e-8": JUNCTION + 1e-8,
               "signed_shape_rate_check": signed,
               "fixed_wavenumber_and_revised_onset_separate": True}
    report = {
        "format": "bressloff-junction-angular-v2", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "implementation_status": "generated angular junction diagnostic",
        "public_claim_level": "finite-grid diagnostic; no continuum or global connection claim",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "stability_claim_allowed": False, "false_claim_flags": ["not_a_source_figure_reproduction", "not_a_global_branch_claim"],
        "conventions": {"parity": "physical real-space b.even inversion for fields; centered Fourier coefficient reversal without conjugation",
                        "residuals": "signed independent 3N/5N checks", "fixed_wavenumber_separate": True,
                        "revised_onset_separate": True},
        "source_report": portable(source, None, "reports/bressloff-hexagon-junction.json"),
        "branch_controls": controls,
        "models": [{"label": label, "m": h.m, "n": h.n, "critical_q": float(h.c["critical_q"]),
                    "critical_mu": float(h.c["critical_mu"]), "fixed_wavenumber": label == "m72-fixed",
                    "onset_convention": "mu / mu_c - 1"} for _, label, h in models],
        "bracket": bracket, "cases": rows,
        "reproducible_cli": "python tools/bressloff_junction_angular.py --source reports/bressloff-hexagon-junction.json --data-root Figure38-122/hexagon_junction --work Figure38-122/junction_angular --out reports/bressloff-junction-angular.json",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (work / "status.txt").write_text(f"complete\ncases={len(rows)}\n\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pause", type=Path, default=None)
    run(p.parse_args())


if __name__ == "__main__":
    main()
