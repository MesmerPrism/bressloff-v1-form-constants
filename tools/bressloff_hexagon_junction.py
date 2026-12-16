"""Finite-cell projection diagnostic at the positive hexagon junction."""

import argparse
import hashlib
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs

import bressloff_connection as cn
import bressloff_oversample as pad
from bressloff_oversample import b
import bressloff_sectors as sectors
from bressloff_orientation_stability import Restricted


JUNCTION = 0.0007097290827631816
RATIOS = (0.995, 0.9975, 1.0025, 1.005)


def inversion_even(x):
    """Physical-space inversion, including the odd-grid half-cell roll."""
    return b.even(x)


def centered_inversion_even(x):
    """Centered Fourier-coefficient inversion without the physical roll."""
    return 0.5 * (x + x[::-1, ::-1])


def project_pair(delta, q, weight):
    """Return ordinary coefficients, slope-weighted coefficients, and delta."""
    ordinary = q.T @ delta
    gram = q.T @ (weight[:, None] * q)
    weighted = np.linalg.solve(gram, q.T @ (weight * delta))
    return ordinary, weighted, delta


def descriptor(path, shape):
    data = Path(path).read_bytes()
    text = str(Path(path).as_posix())
    marker = "Figure38-122/"
    if marker in text:
        text = text[text.index(marker):]
    return {"path": text, "sha256": hashlib.sha256(data).hexdigest(),
            "shape": list(shape), "dtype": "float64"}


def stationary(h, u, excess):
    a = pad.Padded(h, 3 * h.n, excess)
    a5 = pad.Padded(h, 5 * h.n, excess)
    main = float(np.max(abs(a.rhs(u))))
    independent = float(np.max(abs(pad.independent_rhs(a5, u))))
    x, y, z = h.waves.real @ u.ravel() / u.size
    return {"x": float(x), "y": float(y), "z": float(z),
            "product": float(x * y * z), "ratio": float(2 * x / (y + z)),
            "residual_3n": main, "residual_5n": independent,
            "parity": float(b.relative(u, inversion_even(u)))}


def eigenpairs(field, restricted, count=7):
    size = int(np.prod(field.u.shape))
    block = Restricted(field, (0.0, 0.0)) if restricted else sectors.Sector(field, (0.0, 0.0))

    def mv(v):
        z = v.reshape(block.shape)
        return block.action(z).ravel() - v

    op = LinearOperator((size, size), matvec=mv, dtype=float)
    values, vectors = eigs(op, k=min(count, size - 2), which="LR", ncv=24,
                           tol=2e-11, maxiter=180,
                           v0=np.random.default_rng(42).standard_normal(size))
    if np.max(abs(values.imag)) > 1e-11:
        raise ArithmeticError("complex eigenvalues in real junction problem")
    order = np.argsort(values.real)[::-1]
    rows = []
    vecs = []
    for i in order:
        v = vectors[:, i].real
        v /= np.linalg.norm(v)
        rate = float(values[i].real)
        residual = float(np.linalg.norm(block.action(v.reshape(block.shape)).ravel() - (rate + 1) * v))
        state = np.fft.ifft2(np.fft.ifftshift(v.reshape(block.shape), axes=(0, 1)),
                             axes=(0, 1), norm="forward").real
        amps = field.a.h.waves.real @ state.ravel()
        centered = centered_inversion_even(v.reshape(block.shape)).ravel()
        parity_even = float(np.linalg.norm(v - centered) / np.linalg.norm(v))
        parity_odd = float(np.linalg.norm(v + centered) / np.linalg.norm(v))
        if parity_even <= parity_odd:
            share = float(2 * np.sum((amps - amps.mean()) ** 2) /
                          (state.size * np.sum(state * state)))
            parity = "even"
        else:
            share = None
            parity = "odd"
        rows.append({"rate": rate, "residual": residual, "parity": parity,
                     "parity_even_residual": parity_even,
                     "parity_odd_residual": parity_odd,
                     "difference_share": share})
        vecs.append(v)
    return rows, np.asarray(vecs).T


def translations(u):
    out = []
    for axis in (0, 1):
        shape = [1, 1, 1]
        shape[axis] = u.shape[axis]
        k = (np.fft.fftfreq(u.shape[axis]) * u.shape[axis]).reshape(shape)
        out.append(np.fft.ifft(np.fft.fft(u, axis=axis) * (1j * k), axis=axis).real)
    return out


def equal_case(h, excess, work, label):
    u, slope, a = corrected_equal(h, excess)
    solve_residual = float(np.max(abs(a.rhs(u))))
    obs = stationary(h, u, excess)
    field = sectors.Field(a, u)
    slope_lift = field.slope
    even_rows, even_vecs = eigenpairs(field, True, 6)
    shape_indices = [i for i, row in enumerate(even_rows) if row["difference_share"] is not None and row["difference_share"] > .8][:2]
    if len(shape_indices) != 2:
        raise ArithmeticError("did not resolve two inversion-even shape modes")
    q, _ = np.linalg.qr(even_vecs[:, shape_indices])
    full_rows, full_vecs = eigenpairs(field, False, 8)
    tr = translations(u)
    translation_modes = []
    for t in tr:
        translation_modes.append({
            "rate_residual": float(np.linalg.norm(a.derivative(t, slope_lift)) /
                                    np.linalg.norm(t)),
            "inversion_even_leak": float(np.linalg.norm(inversion_even(t)) /
                                         np.linalg.norm(t)),
        })
    q_phys = np.asarray([
        np.fft.ifft2(np.fft.ifftshift(q[:, i].reshape(field.u.shape), axes=(0, 1)),
                     axes=(0, 1), norm="forward").real.ravel()
        for i in range(q.shape[1])
    ]).T
    q_phys, _ = np.linalg.qr(q_phys)
    path = work / f"equal-{label}-n{h.n}.npy"
    np.save(path, u, allow_pickle=False)
    return {"excess": excess, "stationary": obs, "solve_residual": solve_residual,
            "shape_modes": [even_rows[i] for i in shape_indices],
            "shape_rate_split": abs(even_rows[shape_indices[0]]["rate"] - even_rows[shape_indices[1]]["rate"]),
            "full_modes": full_rows, "translation_modes": translation_modes,
            "field": descriptor(path, u.shape), "shape_basis": q, "shape_basis_physical": q_phys,
            "slope": b.response(u, h.bias)[1], "slope_lift": slope_lift,
            "u": u, "field_object": field, "operator": a}


def corrected_equal(h, excess):
    pred = h.cubic(excess)["cubic_amplitude"]
    u, _, _ = h.solve(h.c["critical_mu"] * (1 + excess), pred)
    u = cn.Corrector(h).correct(b.even(u), excess)
    a = pad.Padded(h, 3 * h.n, excess)
    return u, b.response(a.lift(u), h.bias)[1], a


def branch_rows(h, path, equal, work):
    rows = []
    q = equal["shape_basis_physical"]
    a_reference = equal["operator"]
    slope = equal["slope_lift"]
    normalized = {}
    for ratio in RATIOS:
        index = 22 + cn.RATIOS.index(ratio)
        item = path[index]
        u, excess = (item.u, item.e) if hasattr(item, "u") else item
        obs = stationary(h, u, excess)
        same_u, _, _ = corrected_equal(h, excess)
        same_obs = stationary(h, same_u, excess)
        delta = u.ravel() - same_u.ravel()
        ordinary = q.T @ delta
        q_lift = np.asarray([a_reference.lift(q[:, i].reshape(u.shape)).ravel()
                             for i in range(q.shape[1])]).T
        delta_lift = a_reference.lift(delta.reshape(u.shape)).ravel()
        _, weighted, _ = project_pair(delta_lift, q_lift, slope.ravel())
        unit = delta / np.linalg.norm(delta)
        normalized[ratio] = unit
        critical_share = float(np.linalg.norm(q.T @ unit))
        name = f"branch-r{ratio:g}-n{h.n}.npy"
        np.save(work / name, u, allow_pickle=False)
        rows.append({"ratio": ratio, "side": "less_than_one" if ratio < 1 else "greater_than_one",
                     "excess": float(excess), "stationary": obs,
                     "same_gain_equal_residual_3n": same_obs["residual_3n"],
                     "same_gain_equal_residual_5n": same_obs["residual_5n"],
                     "ordinary_projection": ordinary.tolist(), "weighted_projection": weighted.tolist(),
                     "amplitude_invariant": float(np.linalg.norm(ordinary)),
                     "critical_subspace_share": critical_share,
                     "field": descriptor(work / name, u.shape)})
    tangent_pairs = []
    for label, minus, plus in (("outer", .995, 1.005), ("inner", .9975, 1.0025)):
        tm, tp = normalized[minus], normalized[plus]
        centered = tm - tp
        centered /= np.linalg.norm(centered)
        tangent_pairs.append({"label": label, "minus_ratio": minus, "plus_ratio": plus,
                              "paired_dot": float(tm @ tp),
                              "centered_residual": float(np.linalg.norm(
                                  a_reference.derivative(centered.reshape(equal["u"].shape), slope)))})
    return rows, tangent_pairs


def make_report(cases, branches, inputs, cli):
    return {
        "format": "bressloff-hexagon-junction-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "bounded local positive-product hexagon-junction projection diagnostic",
        "public_claim_level": "finite-grid local branch-identity diagnostic; no global connection claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "kernel": "finite", "kind": "even", "cell_degrees": 120, "m": 48,
        "bias": 0.01, "aperture_nodes": 96, "excess_convention": "mu / mu_c - 1",
        "junction_excess_reference": JUNCTION,
        "fields": {"equal_n19": "Figure38-122/hexagon_junction/equal-center-n19.npy",
                    "equal_n25": "Figure38-122/hexagon_junction/equal-center-n25.npy"},
        "inputs": inputs, "cases": cases, "branches": branches,
        "limits": ["The sampled positive-product unequal branches are local finite-grid continuations.",
                   "Mode splitting and projection scales do not establish a continuum or global roll/switched connection.",
                   "The archived report junction value is used as a reference convention, not as an exact root claim."],
        "reproducible_cli": cli,
    }


def run(out, work, ns):
    work.mkdir(parents=True, exist_ok=True)
    status = work / "status.txt"
    status.write_text("running\niterations=0\nresults=starting\n", encoding="utf-8")
    cases, branches, inputs = [], [], {}
    for n in ns:
        if (work.parent / "PAUSE").exists():
            raise RuntimeError("Figure38-122 PAUSE marker appeared")
        h = b.Hexagon("even", n, 48, kernel="finite", bias=.01)
        path_dir = work / f"near-cache-n{n}"
        path_dir.mkdir(exist_ok=True)
        expected = [path_dir / f"near-{n}-{i}.npz" for i in range(22 + len(cn.RATIOS))]
        path = cn.load_near(path_dir, n) if all(p.exists() for p in expected) else cn.near(path_dir, n)
        eq = equal_case(h, JUNCTION, work, "center")
        row = {k: v for k, v in eq.items() if k not in (
            "shape_basis", "shape_basis_physical", "slope", "slope_lift", "u",
            "field_object", "operator")}
        row["n"] = n
        cases.append(row)
        branch_data, tangent_pairs = branch_rows(h, path, eq, work)
        branches.extend([{**r, "n": n} for r in branch_data])
        row["tangent_pairs"] = tangent_pairs
        inputs[f"n{n}"] = {
            "source_report": "reports/bressloff-continuation.json",
            "generator": "tools/bressloff_connection.py:near",
            "cache_directory": f"Figure38-122/hexagon_junction/near-cache-n{n}",
            "states": len(path), "cache_reused": all(p.exists() for p in expected),
        }
        status.write_text(f"running\niterations={len(cases)}\nresults=n{n} complete\n", encoding="utf-8")
    report = make_report(cases, branches, inputs,
                         "python tools/bressloff_hexagon_junction.py --out reports/bressloff-hexagon-junction.json --work Figure38-122/hexagon_junction")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"complete\niterations={len(cases)}\nresults={len(branches)} branch rows\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("Figure38-122/hexagon_junction"))
    parser.add_argument("--n", type=int, nargs="+", default=[19, 25])
    args = parser.parse_args()
    run(args.out, args.work, args.n)


if __name__ == "__main__":
    main()
