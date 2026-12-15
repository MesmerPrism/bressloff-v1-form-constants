"""Track the leading switched-state eigenmode on regenerated N25 states."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs

import bressloff_odd_endpoint as endpoint
import bressloff_odd_switch as odd
from bressloff_oversample import Padded, b

PAUSE = os.getenv("BRESSLOFF_PAUSE_MARKER")
N25_FACTORS = (3, 5, 7)
N45_FACTORS = (3, 5)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def metric_data(h, field, factor, excess):
    a = Padded(h, factor * h.n, excess)
    _, slope = b.response(a.lift(field), h.bias)
    if not np.isfinite(slope).all() or np.any(slope <= 0):
        raise ValueError("nonpositive or nonfinite response slope")
    shape = field.shape

    def metric(x):
        return a.project(slope * a.lift(x.reshape(shape))).ravel()

    def jac(x):
        return a.derivative(x.reshape(shape), slope).ravel()

    return a, slope, metric, jac


def normalized_metric(v, metric):
    n = float(np.sqrt(max(0.0, v @ metric(v))))
    if not np.isfinite(n) or n <= 0:
        raise ValueError("invalid slope-weighted norm")
    return v / n


def translations_metric(field, metric):
    raw = odd._translations(field)
    gram = raw.T @ np.column_stack([metric(raw[:, j]) for j in range(2)])
    vals, vecs = np.linalg.eigh((gram + gram.T) / 2)
    if np.min(vals) <= 1.e-14:
        raise ValueError("translation metric is rank deficient")
    q = raw @ (vecs @ np.diag(1 / np.sqrt(vals)))
    return q


def eigensystem(h, field, excess, factor, seed=None):
    a, slope, metric, jac = metric_data(h, field, factor, excess)
    n = field.size
    op = LinearOperator((n, n), matvec=jac, dtype=float)
    kwargs = dict(k=4, which="LR", ncv=16, tol=2.e-8, maxiter=260,
                  return_eigenvectors=True)
    if seed is not None:
        kwargs["v0"] = np.asarray(seed, dtype=float)
    values, vectors = eigs(op, **kwargs)
    order = np.argsort(values.real)[::-1]
    values, vectors = values[order], vectors[:, order]
    modes = []
    for j in range(len(values)):
        v = np.real_if_close(vectors[:, j], tol=1000)
        if np.iscomplexobj(v):
            raise ValueError("materially complex eigenmode")
        v = normalized_metric(np.asarray(v, dtype=float), metric)
        modes.append(v)
    q = translations_metric(field, metric)
    trans = []
    for v in modes:
        trans.append([float(abs(q[:, j] @ metric(v))) for j in range(2)])
    rates = [float(x.real) for x in values]
    return {
        "response_grid": factor * h.n,
        "rates": rates,
        "imaginary_parts": [float(x.imag) for x in values],
        "neighbor_gaps": [float(rates[j] - rates[j + 1]) for j in range(3)],
        "eigen_residuals_slope_metric": [
            float(np.sqrt(max(0.0, r @ metric(r))))
            for r in [jac(v) - rates[j] * v for j, v in enumerate(modes)]
        ],
        "translation_overlaps": trans,
        "translation_overlap_squared": [float(sum(x * x for x in row)) for row in trans],
        "modes": modes,
    }


def physical_checks(h, field, excess, factors):
    out = {}
    for factor in factors:
        a = Padded(h, factor * h.n, excess)
        out[str(factor)] = {
            "stationary_residual": float(np.max(np.abs(a.rhs(field)))),
            "independent_residual": float(np.max(np.abs(odd.independent_rhs(a, field)))),
        }
    return out


def check_pause():
    if PAUSE and Path(PAUSE).exists():
        raise RuntimeError("pause marker present; stopping before next solve")


def save_array(path, field):
    tmp = path.with_suffix(path.suffix + ".tmp")
    np.save(tmp, field, allow_pickle=False)
    os.replace(Path(str(tmp) + ".npy"), path)


def cross_overlap(previous, current, metric):
    """Absolute cosines in the current metric, renormalizing both sets."""
    old = np.stack([normalized_metric(v, metric) for v in previous])
    new = np.stack([metric(normalized_metric(v, metric)) for v in current])
    return np.abs(old @ new.T).tolist()


def analyze_state(h, field, gain, factor, previous=None):
    check_pause()
    pair = eigensystem(h, field, gain, factor, None if previous is None else previous["modes"][0])
    overlap = None
    assignment = None
    if previous is not None:
        overlap = cross_overlap(previous["modes"], pair["modes"], metric_data(h, field, factor, gain)[2])
        assignment = int(np.argmax(overlap[0]))
    modes = pair.pop("modes")
    pair["mode_overlap_to_previous"] = overlap
    pair["tracked_previous_index"] = assignment
    pair["modes"] = modes
    return pair


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--endpoint", type=Path, default=Path("Figure38-115/switched-45-10.npy"))
    args = p.parse_args()
    check_pause()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    status = args.data_dir / "status.txt"
    status.write_text(f"started pid={os.getpid()}\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="bressloff-switched-modes-"):
        h, _base, _t, rows, _hit, states = endpoint.continue_n25()
        accepted = [(float(alpha), field, float(gain)) for alpha, field, gain in states
                    if alpha in (0, .04, .08, .16, .32, .5, .75, 1, 1.5, 2, 3, 4, 6, 8,
                                 10, 12, 14, 16, 18, 20, 22, 24, 26, 28)]
        if len(accepted) < 10:
            raise RuntimeError("insufficient regenerated N25 states")
        state_rows, previous = [], None
        for index, (alpha, field, gain) in enumerate(accepted):
            save = args.data_dir / f"n25-alpha-{alpha:g}.npy"
            save_array(save, field)
            checks = physical_checks(h, field, gain, N25_FACTORS)
            row = {"normalized_alpha": alpha, "gain": gain, "field": {
                "path": save.name, "sha256": digest(save), "shape": list(field.shape)},
                   "physical_checks": checks}
            try:
                pair = analyze_state(h, field, gain, 3, previous)
                current = {"modes": pair["modes"]}
                previous = current
                row["eigenpairs_3n"] = {k: v for k, v in pair.items() if k != "modes"}
                row["status"] = "resolved"
            except Exception as exc:
                row["status"] = "unresolved"
                row["failure"] = str(exc)
            state_rows.append(row)
            status.write_text(f"pid={os.getpid()} state={index+1}/{len(accepted)} alpha={alpha:g}\n",
                              encoding="utf-8")
        endpoint_path = args.endpoint
        field45 = np.load(endpoint_path, allow_pickle=False)
        h45 = b.Hexagon("even", 45, 48)
        cmp45 = {"field": {"path": "Figure38-115/switched-45-10.npy", "sha256": digest(endpoint_path),
                            "shape": list(field45.shape)},
                 "gain": .10, "physical_checks": physical_checks(h45, field45, .10, N45_FACTORS)}
        try:
            pair45 = eigensystem(h45, field45, .10, 3)
            cmp45["eigenpairs_3n"] = {k: v for k, v in pair45.items() if k != "modes"}
            cmp45["status"] = "resolved"
        except Exception as exc:
            cmp45["status"] = "unresolved"
            cmp45["failure"] = str(exc)
    report = {
        "format": "bressloff-switched-modes-v1",
        "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "implementation_status": "bounded independent N25 switched eigenmode tracking",
        "public_claim_level": "finite-grid mode-tracking diagnostic; no identity or global branch claim",
        "retained_orientations": 48, "bias": .01,
        "continuation_source": "bressloff_odd_endpoint.continue_n25 regenerated states",
        "states": state_rows, "n45_comparison": cmp45,
        "evidence": "Cosines in the current slope metric, neighboring gaps, translation overlaps, and 3N/5N/7N physical residuals are recorded where solves resolve.",
        "limits": ["Sparse alpha samples do not establish continuous eigenmode identity.",
                   "The 3N eigenpairs are a finite response-grid diagnostic; N25 and N45 cutoffs are not continuum evidence.",
                   "A solver or branch guard failure is unresolved, not evidence of mode loss or branch disconnection."],
        "next_discriminating_step": "At the smallest observed overlap or gap, add a midpoint state and independently repeat the neighboring eigenpair solve at 5N with residual and translation controls.",
        "reproducible_cli": "python tools/bressloff_switched_modes.py --data-dir replay/switched_modes --out replay/bressloff-switched-modes.json",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n", encoding="utf-8")
    status.write_text(f"completed pid={os.getpid()} report={args.out.name} states={len(state_rows)}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
