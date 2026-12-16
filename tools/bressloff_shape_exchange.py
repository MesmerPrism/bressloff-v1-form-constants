"""Bounded local Figure 38 shape/exchange diagnostic."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, fftshift, ifft2, ifftshift
from scipy.sparse.linalg import LinearOperator, eigs

CONTINUATION_TARGETS = (.6794, .679739, .72, .80, .90, .95, .995)
CONTROLS = (.995, .9975, 1.0025, 1.005)
PARITY_TOL = 1e-6
EIGEN_TOL = 1e-11
IMAGINARY_TOL = 1e-10
OVERLAP_TOL = .95


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pause(marker):
    if marker and Path(marker).exists():
        raise RuntimeError(f"pause marker present: {marker}")


def reflection(u):
    """Apply u[i,(-i-j)%n,(-k)%M], keeping orientation index 0 fixed."""
    n = u.shape[0]
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    spatial = u[i, (-i - j) % n, :]
    return np.roll(spatial[..., ::-1], 1, axis=-1)


def spectral_reflection(v):
    physical = ifft2(ifftshift(v, axes=(0, 1)), axes=(0, 1), norm="forward").real
    reflected = reflection(physical)
    return fftshift(fft2(reflected, axes=(0, 1), norm="forward"), axes=(0, 1)).real


def amplitudes(h, u):
    return h.waves.real @ u.ravel() / u.size


def descriptor(path, u, relative_path):
    return {
        "path": relative_path,
        "sha256": sha256(path),
        "shape": list(u.shape),
        "dtype": str(u.dtype),
    }


def centred_leakage(v, n):
    ii, jj = np.indices(v.shape[:2])
    ci = ii - v.shape[0] // 2
    cj = jj - v.shape[1] // 2
    mask = np.abs(ci - cj) > n // 2
    return float(np.linalg.norm(v[mask]) / np.linalg.norm(v))


def mode_row(h, block, block5, v, rate, imaginary, n, finite_difference):
    v = v / np.linalg.norm(v)
    raw = block.action(v.reshape(block.shape)).ravel()
    eigen_residual = float(np.linalg.norm(raw - (rate + 1) * v))
    reflected = spectral_reflection(v.reshape(block.shape)).ravel()
    even_error = float(np.linalg.norm(v - reflected))
    odd_error = float(np.linalg.norm(v + reflected))
    parity = "even" if even_error <= odd_error else "odd"
    selected_error = even_error if parity == "even" else odd_error
    state = ifft2(
        ifftshift(v.reshape(block.shape), axes=(0, 1)),
        axes=(0, 1), norm="forward"
    ).real
    projection = h.waves.real @ state.ravel()
    difference_share = float(
        2 * np.sum((projection - projection.mean()) ** 2)
        / (state.size * np.sum(state * state))
    )
    jacobian5 = float(np.linalg.norm(
        block5.action(v.reshape(block5.shape)).ravel() - (rate + 1) * v
    ))
    normalized_projection = projection / np.linalg.norm(projection)
    return {
        "rate": float(rate),
        "imaginary_rate": float(imaginary),
        "eigen_residual": eigen_residual,
        "jacobian_residual_5n": jacobian5,
        "finite_difference_residual_5n": finite_difference,
        "exchange_parity": parity,
        "exchange_even_residual": even_error,
        "exchange_odd_residual": odd_error,
        "selected_parity_residual": selected_error,
        "parity_margin": float(abs(even_error - odd_error)),
        "difference_share": difference_share,
        "amplitude_projection_normalized": normalized_projection.tolist(),
        "mode_leakage_abs_i_minus_j_gt_N_over_2": centred_leakage(
            v.reshape(block.shape), n
        ),
        "vector": v,
    }


def validate_mode(mode, require_shape=True):
    if not np.isfinite(mode["rate"]) or abs(mode["imaginary_rate"]) > IMAGINARY_TOL:
        raise ArithmeticError("nonfinite or complex shape rate")
    if mode["eigen_residual"] > EIGEN_TOL:
        raise ArithmeticError("shape eigen residual failed")
    if not require_shape:
        return
    if mode["selected_parity_residual"] > PARITY_TOL:
        raise ArithmeticError("exchange parity residual failed")
    if mode["difference_share"] < .8:
        raise ArithmeticError("shape amplitude projection failed")
    p = np.asarray(mode["amplitude_projection_normalized"])
    if mode["exchange_parity"] == "even":
        good = abs(p[1] - p[2]) < PARITY_TOL and abs(p[0]) > .5
    else:
        good = abs(p[0]) < PARITY_TOL and abs(abs(p[1]) - abs(p[2])) < PARITY_TOL and p[1] * p[2] < 0
    if not good:
        raise ArithmeticError("wrong exchange amplitude projection")


def growth_label(rates):
    if max(rates.values()) <= 0:
        return "neither measured shape grows"
    if rates.get("even", -np.inf) > 0 and rates.get("odd", -np.inf) > 0:
        return "both measured shapes grow"
    if rates.get("even", -np.inf) > 0:
        return "in X,Y=Z subspace"
    return "transverse to X,Y=Z subspace"


def analyse(h, pad, sectors, restricted, probe, u, excess, ratio, marker):
    pause(marker)
    a3 = pad.Padded(h, 3 * h.n, excess)
    a5 = pad.Padded(h, 5 * h.n, excess)
    field3 = sectors.Field(a3, u)
    field5 = sectors.Field(a5, u)
    block = restricted(field3, (0.0, 0.0))
    block5 = restricted(field5, (0.0, 0.0))
    size = int(np.prod(block.shape))
    operator = LinearOperator(
        (size, size),
        matvec=lambda v: block.action(v.reshape(block.shape)).ravel() - v,
        dtype=float,
    )
    values, vectors = eigs(
        operator, k=8, which="LR", ncv=28, tol=2e-11, maxiter=220,
        v0=np.random.default_rng(42).standard_normal(size),
    )
    modes = []
    for index in np.argsort(values.real)[::-1]:
        vector = vectors[:, index].real
        rate = float(values[index].real)
        finite = probe(
            a5, u, (0.0, 0.0), block.ix, block.iy,
            vector.reshape(block.shape), rate, order=96,
        )
        mode = mode_row(
            h, block, block5, vector, rate, float(values[index].imag),
            h.n, finite["finite_difference_residual"],
        )
        validate_mode(mode, require_shape=False)
        modes.append(mode)
    candidates = [mode for mode in modes if mode["difference_share"] > .8]
    by_parity = {}
    for mode in candidates:
        by_parity.setdefault(mode["exchange_parity"], mode)
    if set(by_parity) != {"even", "odd"}:
        raise ArithmeticError("missing two distinct exchange shape parities")
    shapes = sorted((by_parity["even"], by_parity["odd"]), key=lambda mode: mode["rate"], reverse=True)
    for mode in shapes:
        validate_mode(mode)
    vectors_by_parity = {}
    checks = []
    for mode in shapes:
        vector = mode["vector"]
        vectors_by_parity[mode["exchange_parity"]] = vector
        reflected = spectral_reflection(vector.reshape(block.shape))
        jacobian = block.action(vector.reshape(block.shape)) - vector.reshape(block.shape)
        reflected_jacobian = block.action(reflected) - reflected
        checks.append({
            "parity": mode["exchange_parity"],
            "rate": mode["rate"],
            "commutator_relative": float(
                np.linalg.norm(reflected_jacobian - spectral_reflection(jacobian))
                / np.linalg.norm(vector)
            ),
            "mode_leakage_abs_i_minus_j_gt_N_over_2": mode[
                "mode_leakage_abs_i_minus_j_gt_N_over_2"
            ],
        })
    for mode in modes:
        mode.pop("vector")
    x, y, z = amplitudes(h, u)
    stationary = {
        "x": float(x), "y": float(y), "z": float(z),
        "ratio": float(2 * x / (y + z)),
        "residual_3n": float(np.max(abs(a3.rhs(u)))),
        "residual_5n": float(np.max(abs(a5.rhs(u)))),
        "reflection_field_relative": float(
            np.linalg.norm(u - reflection(u)) / np.linalg.norm(u)
        ),
    }
    rates = {mode["exchange_parity"]: mode["rate"] for mode in shapes}
    growth = growth_label(rates)
    return {
        "ratio_target": ratio,
        "excess": float(excess),
        "stationary": stationary,
        "leading_shape_modes": shapes,
        "shape_pair_overlap": float(abs(np.dot(
            vectors_by_parity["even"], vectors_by_parity["odd"])
        )),
        "all_inversion_even_modes": modes,
        "per_vector_reflection_checks": checks,
        "growing_direction": growth,
        "degeneracy_note": "Modes are matched by exchange parity; no rank-only label is used.",
        "_vectors": vectors_by_parity,
    }


def continuation(cn, h, seed_path, seed_excess, targets, marker, status):
    seed = np.load(seed_path, allow_pickle=False)
    x, y, z = amplitudes(h, seed)
    point = cn.arc.Point(seed, float(x), float((y + z) / 2), float(seed_excess))
    states = []
    for ratio in targets:
        pause(marker)
        point = cn.constrained(h, point, np.array([1.0, -ratio]), 0.0)
        states.append((ratio, point.u.copy(), float(point.e)))
        status.write_text(
            f"running\nratio={ratio}\nresults=corrected\n", encoding="utf-8"
        )
    return states


def parity_brackets(rows):
    brackets = []
    for left, right in zip(rows, rows[1:]):
        for parity in ("even", "odd"):
            left_mode = next(m for m in left["leading_shape_modes"] if m["exchange_parity"] == parity)
            right_mode = next(m for m in right["leading_shape_modes"] if m["exchange_parity"] == parity)
            if left_mode["rate"] * right_mode["rate"] > 0:
                continue
            cosine = left["_vectors"][parity] @ right["_vectors"][parity]
            if abs(cosine) < OVERLAP_TOL:
                raise ArithmeticError("insufficient adjacent parity overlap")
            brackets.append({
                "parity": parity,
                "lower_ratio": left["ratio_target"],
                "upper_ratio": right["ratio_target"],
                "lower_rate": left_mode["rate"],
                "upper_rate": right_mode["rate"],
                "adjacent_cosine": float(abs(cosine)),
                "lower_selected_parity_residual": left_mode["selected_parity_residual"],
                "upper_selected_parity_residual": right_mode["selected_parity_residual"],
                "lower_jacobian_residual_5n": left_mode["jacobian_residual_5n"],
                "upper_jacobian_residual_5n": right_mode["jacobian_residual_5n"],
            })
    if len(brackets) != 3:
        raise ArithmeticError(f"expected three parity sign brackets, found {len(brackets)}")
    return brackets


def run(args):
    pause(args.pause)
    sys.path.insert(0, str(args.repo_tools))
    import bressloff_connection as cn
    import bressloff_hexagon as hx
    import bressloff_oversample as pad
    import bressloff_sectors as sectors
    from bressloff_orientation_stability import Restricted
    from bressloff_sector_probe import probe

    fold_report = json.loads(args.fold_report.read_text())
    junction_report = json.loads(args.junction_report.read_text())
    seed_excess = float(fold_report["root_n25"]["metrics"]["excess"])
    if sha256(args.fold_seed) != "9201f897b652428895866f16137ca761af506365c4c2e31ad254abab1e556eaa":
        raise ArithmeticError("unexpected root-n25 seed hash")
    h = hx.Hexagon("even", 25, 48, kernel="finite", bias=.01)
    args.work.mkdir(parents=True, exist_ok=True)
    args.shapes.mkdir(parents=True, exist_ok=True)
    status = args.work / "status.txt"
    status.write_text("running\nresults=starting\n", encoding="utf-8")
    states = continuation(cn, h, args.fold_seed, seed_excess, CONTINUATION_TARGETS, args.pause, status)
    archived = {}
    archived_hashes = {}
    for item in junction_report["branches"]:
        if item["n"] != 25:
            continue
        ratio = float(item["ratio"])
        field = args.junction_dir / f"branch-r{ratio:g}-n25.npy"
        if ratio in CONTROLS:
            if sha256(field) != item["field"]["sha256"]:
                raise ArithmeticError(f"junction field SHA mismatch at {ratio}")
            archived[ratio] = (np.load(field, allow_pickle=False), float(item["excess"]))
            archived_hashes[ratio] = item["field"]["sha256"]
    if set(archived) != set(CONTROLS):
        raise ArithmeticError("missing archived N25 control")
    state_map = {ratio: (field, excess, "continuation") for ratio, field, excess in states}
    for ratio, (field, excess) in archived.items():
        state_map[ratio] = (field, excess, "archived_junction_control")
    rows = []
    for ratio in sorted(state_map):
        pause(args.pause)
        field, excess, input_kind = state_map[ratio]
        output = args.shapes / f"shape-ratio-{ratio:.6f}-n25.npy"
        np.save(output, field, allow_pickle=False)
        row = analyse(h, pad, sectors, Restricted, probe, field, excess, ratio, args.pause)
        row["field"] = descriptor(output, field, f"Figure38-123/shape_exchange/shapes/{output.name}")
        row["input_kind"] = input_kind
        rows.append(row)
    rows.sort(key=lambda row: row["ratio_target"])
    for index, row in enumerate(rows):
        row["adjacent_cosine_by_parity"] = {}
        if index:
            for parity in ("even", "odd"):
                cosine = row["_vectors"][parity] @ rows[index - 1]["_vectors"][parity]
                if abs(cosine) < OVERLAP_TOL:
                    raise ArithmeticError("insufficient adjacent parity overlap")
                row["adjacent_cosine_by_parity"][parity] = float(abs(cosine))
    brackets = parity_brackets(rows)
    for row in rows:
        row.pop("_vectors")
    report = {
        "format": "bressloff-shape-exchange-v3",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "bounded N25 X<Y continuation and archived junction-control exchange diagnostic",
        "public_claim_level": "finite-grid local diagnostic; no global branch connection claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "kernel": "finite", "kind": "even", "n": 25, "m": 48, "bias": .01,
        "excess_convention": "mu / mu_c - 1",
        "exchange_operator": "u[i,(-i-j)%n,(-k)%M] via roll(u[...,::-1],1,axis=-1)",
        "source_inputs": {
            "junction_report": "reports/bressloff-hexagon-junction.json",
            "junction_report_sha256": sha256(args.junction_report),
            "fold_report": "reports/bressloff-fold-refinement.json",
            "fold_report_sha256": sha256(args.fold_report),
            "fold_seed": descriptor(args.fold_seed, np.load(args.fold_seed, allow_pickle=False), "Figure38-121/fold_refinement/root-n25.npy"),
            "fold_seed_excess": seed_excess,
            "junction_controls": [
                {"ratio": ratio, "field_path": f"Figure38-122/hexagon_junction/branch-r{ratio:g}-n25.npy", "field_sha256": archived_hashes[ratio]}
                for ratio in CONTROLS
            ],
        },
        "rows": rows,
        "sign_brackets": brackets,
        "limits": [
            "The square Fourier truncation does not commute globally; per-vector commutators and leakage are reported.",
            "Both leading shape modes pass 5N Jacobian, parity, projection, and overlap guards.",
            "Sign brackets are local sampled evidence only; no global branch connection or exact fold claim is made.",
        ],
        "reproducible_cli": "python tools/bressloff_shape_exchange.py --repo-tools tools --fold-report reports/bressloff-fold-refinement.json --fold-seed Figure38-121/fold_refinement/root-n25.npy --junction-report reports/bressloff-hexagon-junction.json --junction-dir Figure38-122/hexagon_junction --out reports/bressloff-shape-exchange.json --work Figure38-123/shape_exchange --shapes Figure38-123/shape_exchange/shapes --pause Figure38-123/PAUSE",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = args.shapes / "SHA256SUMS"
    manifest.write_text(
        "\n".join(f"{sha256(path)}  {path.name}" for path in sorted(args.shapes.glob("*.npy"))) + "\n",
        encoding="utf-8",
    )
    status.write_text(f"complete\nresults={len(rows)} states\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("repo-tools", "fold-report", "fold-seed", "junction-report", "junction-dir", "out", "work", "shapes", "pause"):
        parser.add_argument(f"--{name}", dest=name.replace("-", "_"), type=Path, required=True)
    run(parser.parse_args())
