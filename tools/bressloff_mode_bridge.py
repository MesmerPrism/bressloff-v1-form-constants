"""Bounded N25-to-N45 mode bridge across the Figure 38 instability gap."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs
from scipy.signal import resample

from bressloff_odd_compare import optimized_distance
import bressloff_odd_switch as odd
from bressloff_oversample import Padded, b, independent_rhs
from bressloff_beyond import Solver

PAUSE = os.getenv("BRESSLOFF_PAUSE_MARKER")
N25_GAIN = 0.08391707638957276
TARGET_GAINS = (0.0875, 0.0925, 0.09625, 0.10)
FACTORS = (3, 5, 7)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def metric_data(h, field, gain, factor):
    padded = Padded(h, factor * h.n, gain)
    _, slope = b.response(padded.lift(field), h.bias)
    if not np.isfinite(slope).all() or np.any(slope <= 0):
        raise ValueError("nonpositive or nonfinite response slope")
    shape = field.shape

    def metric(x):
        return padded.project(slope * padded.lift(x.reshape(shape))).ravel()

    return padded, metric


def metric_normalize(v, metric):
    norm = float(np.sqrt(max(0.0, v @ metric(v))))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("invalid slope metric norm")
    return v / norm


def translations_metric(field, metric):
    raw = odd._translations(field)
    gram = raw.T @ np.column_stack([metric(raw[:, j]) for j in range(2)])
    vals, vecs = np.linalg.eigh((gram + gram.T) / 2)
    if np.min(vals) <= 1.e-14:
        raise ValueError("translation metric is rank deficient")
    return raw @ (vecs @ np.diag(1 / np.sqrt(vals)))


def physical_checks(h, field, gain):
    out = {}
    for factor in FACTORS:
        p = Padded(h, factor * h.n, gain)
        out[f"{factor}N"] = {
            "stationary_residual_inf": float(np.max(np.abs(p.rhs(field)))),
            "independent_residual_inf": float(np.max(np.abs(independent_rhs(p, field)))),
        }
    return out


def amplitudes(h, field):
    values = h.waves.conj() @ field.ravel() / field.size
    return {
        "magnitudes": np.abs(values).tolist(),
        "product_magnitude": float(abs(np.prod(values))),
        "product_phase": float(np.angle(np.prod(values))),
    }


def correct_fixed_gain(h, start, base, gain, max_newton=16):
    """3N bordered Newton; 5N and 7N are independent checks."""
    u = start.copy()
    translations = odd._translations(base)
    history, codes = [], []
    for _ in range(max_newton):
        p = Padded(h, 3 * h.n, gain)
        response, slope = b.response(p.lift(u), h.bias)
        f = p.rhs(u)
        gauges = translations.T @ (u - base).ravel()
        merit = max(float(np.max(np.abs(f))), float(np.max(np.abs(gauges))))
        history.append(merit)
        if merit <= 8e-13:
            break

        def action(v):
            du = v[:-2].reshape(u.shape)
            top = p.derivative(du, slope).ravel() + translations[:, 0] * v[-2] + translations[:, 1] * v[-1]
            return np.r_[top, translations.T @ du.ravel()]

        op = LinearOperator((u.size + 2, u.size + 2), matvec=action, dtype=float)
        pre_field = Solver(h).preconditioner(p.mu, slope)
        pre = LinearOperator((u.size + 2, u.size + 2),
                             matvec=lambda v: np.r_[-pre_field @ v[:-2], v[-2:]], dtype=float)
        step, code = __import__("scipy.sparse.linalg", fromlist=["gmres"]).gmres(
            op, np.r_[-f.ravel(), -gauges], M=pre, rtol=2e-10, atol=2e-13, restart=70, maxiter=12)
        codes.append(int(code))
        if code or not np.all(np.isfinite(step)):
            break
        old = merit
        accepted = False
        for scale in (1., .5, .25, .125, .0625):
            trial = u + scale * step[:-2].reshape(u.shape)
            tf = Padded(h, 3 * h.n, gain).rhs(trial)
            tg = translations.T @ (trial - base).ravel()
            if max(float(np.max(np.abs(tf))), float(np.max(np.abs(tg)))) < old:
                u, accepted = trial, True
                break
        if not accepted:
            break
    return u, {"status": "converged" if history and history[-1] <= 8e-13 else "inconclusive_failure",
               "iterations": len(history), "residual_history": history, "gmres_codes": codes}


def eigensystem(h, field, gain, factor, seed=None):
    p, metric = metric_data(h, field, gain, factor)
    slope = b.response(p.lift(field), h.bias)[1]
    n = field.size
    op = LinearOperator((n, n), matvec=lambda x: p.derivative(x.reshape(field.shape), slope).ravel(), dtype=float)
    kwargs = dict(k=1, which="LR", ncv=12, tol=5e-9, maxiter=220, return_eigenvectors=True)
    if seed is not None:
        kwargs["v0"] = seed
    else:
        kwargs["v0"] = np.random.default_rng(116).normal(size=n)
    values, vectors = eigs(op, **kwargs)
    order = np.argsort(values.real)[::-1]
    rates, modes = [], []
    for j in order:
        v = np.real_if_close(vectors[:, j], tol=1000)
        if np.iscomplexobj(v):
            raise ValueError("materially complex eigenmode")
        v = metric_normalize(np.asarray(v, dtype=float), metric)
        rate = float(values[j].real)
        rates.append(rate)
        modes.append(v)
    trans = translations_metric(field, metric)
    residuals = [float(np.sqrt(max(0., r @ metric(r))))
                 for r in [p.derivative(v.reshape(field.shape), b.response(p.lift(field), h.bias)[1]).ravel() - rate * v
                            for rate, v in zip(rates, modes)]]
    leakage = [[float(abs(trans[:, k] @ metric(v))) for k in range(2)] for v in modes]
    return {"response_grid": factor * h.n, "rates": rates, "eigen_residuals_slope_metric": residuals,
            "translation_leakage_metric_overlaps": leakage,
            "modes": modes}


def check_on_finer(h, field, gain, mode):
    """Test the 3N vector directly against the 5N Jacobian."""
    p, metric = metric_data(h, field, gain, 5)
    v = metric_normalize(mode, metric)
    jv = p.derivative(v.reshape(field.shape), b.response(p.lift(field), h.bias)[1]).ravel()
    rate = float(v @ metric(jv))
    r = jv - rate*v
    residual = float(np.sqrt(r @ metric(r)))
    if not 0 <= residual < rate:
        raise ValueError("positive mode unresolved at 5N")
    return dict(response_grid=5*h.n,
                quotient=rate, metric_residual=residual, method="3N vector tested at 5N")


def analyze(args):
    if PAUSE and Path(PAUSE).exists():
        raise RuntimeError("pause marker present; refusing to launch")
    n25_path, n45_path = args.n25, args.n45
    f25, f45 = np.load(n25_path, allow_pickle=False), np.load(n45_path, allow_pickle=False)
    if f25.shape != (25, 25, 48) or f45.shape != (45, 45, 48):
        raise ValueError("input shapes must be (25,25,48) and (45,45,48)")
    if not np.isfinite(f25).all() or not np.isfinite(f45).all():
        raise ValueError("inputs must be finite")
    h25, h45 = b.Hexagon("even", 25, 48), b.Hexagon("even", 45, 48)
    result = {"inputs": {"n25": {"path": "Figure38-116/switched_modes/n25-alpha-28.npy", "shape": list(f25.shape), "sha256": digest(n25_path), "gain": N25_GAIN},
                          "n45": {"path": "Figure38-115/switched-45-10.npy", "shape": list(f45.shape), "sha256": digest(n45_path), "gain": .10}},
              "n25_checks": physical_checks(h25, f25, N25_GAIN), "n25_amplitudes": amplitudes(h25, f25),
              "n45_endpoint_checks": physical_checks(h45, f45, .10), "n45_endpoint_amplitudes": amplitudes(h45, f45),
              "bridge": []}
    start = f25
    for axis in (0, 1):
        start = resample(start, 45, axis=axis)
    base = start.copy()
    coarse = eigensystem(h25, f25, N25_GAIN, 3)
    previous_mode = coarse.pop("modes")[0].reshape(f25.shape)
    result["n25_mode"] = coarse
    for axis in (0, 1):
        previous_mode = resample(previous_mode, 45, axis=axis)
    previous_mode = previous_mode.ravel()
    last, last_gain = None, N25_GAIN
    for gain in TARGET_GAINS:
        if PAUSE and Path(PAUSE).exists():
            raise RuntimeError("pause marker appeared; stopping before next gain")
        prediction = start if last is None else start + (gain-last_gain)*(start-last)/(last_gain-old_gain)
        field, solve = correct_fixed_gain(h45, prediction, base, gain)
        if solve["status"] != "converged":
            raise RuntimeError(f"unresolved step at {gain}: {solve}")
        last, old_gain, last_gain = start, last_gain, gain
        checks = physical_checks(h45, field, gain)
        if not all(0 <= x < 1e-10 for d in checks.values() for x in d.values()):
            raise ValueError(f"unresolved residual at {gain}")
        a = amplitudes(h45, field)
        if min(a["magnitudes"]) < .01 or abs(a["product_phase"] + 1.578) > .05:
            raise ValueError("branch guard failed")
        pair3 = eigensystem(h45, field, gain, 3, previous_mode)
        v3 = pair3["modes"][0]
        _, metric3 = metric_data(h45, field, gain, 3)
        overlap = abs(float(metric_normalize(previous_mode, metric3) @ metric3(v3)))
        previous_mode = v3
        pair5 = check_on_finer(h45, field, gain, v3)
        row = {"gain": gain, "solver": solve, "physical_checks": checks,
               "amplitudes": amplitudes(h45, field), "field_rms": float(np.sqrt(np.mean(field * field))),
               "field_change_from_n25_prolongation_rms": float(np.sqrt(np.mean((field - base) ** 2))),
               "eigen_3n": {k: v for k, v in pair3.items() if k != "modes"},
               "eigen_5n": {k: v for k, v in pair5.items() if k != "modes"},
               "mode_overlap_to_previous_3n_same_metric": overlap,
               "field_file": f"n45-gain-{gain:.5f}.npy"}
        result["bridge"].append(row)
        np.save(args.out_dir / f"n45-gain-{gain:.5f}.npy", field, allow_pickle=False)
        row["sha256"] = digest(args.out_dir / row["field_file"])
        start = field
        args.status.write_text(f"pid={os.getpid()} gain={gain} status={solve['status']} outputs={args.out_dir}\n", encoding="utf-8")
    result["comparison"] = {"endpoint_gain": .10, "endpoint_vs_last_bridge_field_rms": float(np.sqrt(np.mean((f45 - start) ** 2))),
                             "endpoint_vs_last_bridge_translation_distance": optimized_distance(start, f45, h45)}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n25", type=Path, required=True)
    p.add_argument("--n45", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--status", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.status.write_text(f"started pid={os.getpid()} outputs={args.out_dir}\n", encoding="utf-8")
    report = analyze(args)
    args.out.write_text(json.dumps({"format": "bressloff-mode-bridge-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "implementation_status": "bounded N25-to-N45 fixed-gain bridge with 3N correction and 5N/7N checks",
        "public_claim_level": "finite-grid diagnostic; no global mode identity or branch claim", "evidence": report,
        "limits": ["A prolongated N25 start is a seed, not a proof of branch connection.", "A positive ARPACK pair is an actual witness, not a maximum-spectrum proof.", "Residuals above strict tolerance remain reported and unresolved."],
        "next_discriminating_step": "At the smallest same-metric overlap or largest residual, independently repeat a midpoint with a smaller gain step and a fresh 7N correction.",
        "reproducible_cli": "python tools/bressloff_mode_bridge.py --n25 Figure38-116/switched_modes/n25-alpha-28.npy --n45 Figure38-115/switched-45-10.npy --out-dir replay/mode_bridge --out replay/bressloff-mode-bridge.json --status replay/mode_bridge/status.txt"}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.status.write_text(f"completed pid={os.getpid()} report={args.out} outputs={args.out_dir}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
