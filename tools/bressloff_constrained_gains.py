"""Portable online and replayable two-gain constrained-X study."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

FIELD_SHAPE = (45, 45, 48)
GAINS = (0.025, 0.10)
RAW_DIGESTS = {
    0.025: "0d2a1c8ea49d00caddeffa693ff0684e11f0d314816979451d7c93b7eed6e704",
    0.10: "af002c0dee92573ca477031a9e143d7d1be96a4e54ae7969bd6e418300a78fef",
}


def study_paths(root, data_root=None):
    root = Path(root)
    if data_root is None:
        data = root / "Figure38-125" / "constrained_gains"
    else:
        data = Path(data_root) / "Figure38-125" / "constrained_gains"
    return {
        "raw_025": root / "Figure38-connection" / "forward-45-4.npy",
        "raw_100": root / "Figure38-connection" / "forward-45-13.npy",
        "baseline_100": data / "baseline-e100-corrected.npy",
        "x0_025": data / "x0-e025.npy",
        "x0_100": data / "x0-e100.npy",
    }


def reported_data_path(path):
    return (Path("Figure38-125") / "constrained_gains" /
            path.name).as_posix()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def require_digest(actual, expected):
    if actual.lower() != expected.lower():
        raise ValueError("digest mismatch")


def validate_field(field, shape=None):
    expected_shape = FIELD_SHAPE if shape is None else tuple(shape)
    if field.shape != expected_shape:
        raise ValueError("unexpected field shape")
    if field.dtype != np.dtype("float64"):
        raise ValueError("field must be float64")
    if not np.isfinite(field).all():
        raise ValueError("field contains non-finite values")


def validate_gain_record(record, expected_gain):
    if float(record.get("gain", -1)) != expected_gain:
        raise ValueError("wrong gain record")


def centered_inversion(field):
    indices = (-np.arange(field.shape[0])) % field.shape[0]
    return field[np.ix_(indices, indices)]


def project(vector, q):
    return np.asarray(vector) - np.dot(vector, q) * q


def projected_even(vector, q, shape, even):
    value = np.asarray(even(np.asarray(vector).reshape(shape))).ravel()
    return project(value, q)


def projected_action(vector, q, shape, even, jacobian):
    p_vector = projected_even(vector, q, shape, even)
    return project(jacobian(p_vector), q) + (vector - p_vector)


def projected_preconditioner(vector, q, shape, even, preconditioner):
    p_vector = projected_even(vector, q, shape, even)
    return (project(preconditioner(p_vector), q) +
            (vector - p_vector))


def file_record(path, root):
    field = np.load(path, mmap_mode="r", allow_pickle=False)
    return {
        "file": Path(path).relative_to(root).as_posix(),
        "sha256": digest(path),
        "shape": list(field.shape),
        "dtype": str(field.dtype),
        "size_bytes": Path(path).stat().st_size,
    }


def pause_present(root):
    return any((Path(root) / name / "PAUSE").exists()
               for name in ("Figure38-123", "Figure38-124", "Figure38-125"))


def require_no_pause(root):
    if pause_present(root):
        raise RuntimeError("PAUSE present")


def load_verified(path, expected=None, shape=None):
    if expected is not None:
        require_digest(digest(path), expected)
    field = np.load(path, allow_pickle=False)
    validate_field(field, shape)
    return field


def amplitudes(hexagon, field):
    return np.asarray(hexagon.waves.real @ field.ravel() / field.size,
                      dtype=float)


def backend():
    import bressloff_oversample as oversample
    return oversample


def check_anchor(oversample, hexagon, operator5, operator7, field, gain):
    values = amplitudes(hexagon, field)
    lower = 0.09 if gain == 0.025 else 0.15
    if not (values[0] > 0 and values[0] < 0.025 * min(values[1:]) and
            values[1] > lower and values[2] > lower):
        raise ValueError("anchor sign or small-arm guard failed")
    residual5 = float(np.max(abs(operator5.rhs(field))))
    residual7 = float(np.max(abs(oversample.independent_rhs(operator7, field))))
    if residual5 > 1e-12 or residual7 > 1e-12:
        raise ValueError("anchor residual exceeds tolerance")
    if np.max(abs(centered_inversion(field) - field)) > 1e-12:
        raise ValueError("anchor inversion mismatch")
    return values, residual5, residual7


def metrics(oversample, hexagon, field, anchor, gain, source, stored):
    operator5 = oversample.Padded(hexagon, 5 * hexagon.n, gain)
    operator7 = oversample.Padded(hexagon, 7 * hexagon.n, gain)
    raw = np.asarray(hexagon.waves.real[0], dtype=float).ravel()
    q = raw / np.linalg.norm(raw)
    values = amplitudes(hexagon, field)
    response5 = operator5.rhs(field)
    response7 = oversample.independent_rhs(operator7, field)
    lam = float(np.dot(response5.ravel(), q))
    forced5 = float(np.max(abs(response5 - lam * q.reshape(field.shape))))
    forced7 = float(np.max(abs(response7 - lam * q.reshape(field.shape))))
    inversion = float(np.max(abs(centered_inversion(field) - field)))
    row = {
        "gain": gain,
        "source_file": source,
        "stored_file": reported_data_path(stored),
        "sha256": digest(stored),
        "shape": list(field.shape),
        "dtype": str(field.dtype),
        "amplitudes": [float(value) for value in values],
        "forcing_lambda": lam,
        "forcing_lambda_x": lam / np.sqrt(2 * field.size),
        "full_x_wave_rms": float(oversample.b.mode_rms(field)),
        "unforced_residual_5n": float(np.max(abs(response5))),
        "forced_residual_5n": forced5,
        "unforced_residual_7n": float(np.max(abs(response7))),
        "forced_residual_7n": forced7,
        "inversion_mismatch": inversion,
        "forced_to_anchor_motion": float(
            np.linalg.norm(field - anchor) / np.linalg.norm(anchor)
        ),
    }
    numeric = [value for value in row.values()
               if isinstance(value, (int, float, np.integer, np.floating))]
    if not np.isfinite(np.asarray(numeric, dtype=float)).all():
        raise ValueError("non-finite diagnostic")
    motion = row["forced_to_anchor_motion"]
    if (abs(values[0]) > 1e-12 or values[1] <= 0 or values[2] <= 0 or
            row["full_x_wave_rms"] <= 0 or forced5 > 1e-12 or
            forced7 > 1e-12 or inversion > 1e-12 or motion >= 0.025):
        raise ValueError("forced-state validation failed")
    return row


def solve_x0(oversample, hexagon, anchor, gain, pause_callback=None):
    operator5 = oversample.Padded(hexagon, 5 * hexagon.n, gain)
    raw = np.asarray(hexagon.waves.real[0], dtype=float).ravel()
    q = raw / np.linalg.norm(raw)
    field = projected_even(anchor.ravel(), q, anchor.shape,
                           oversample.b.even).reshape(anchor.shape)
    solver = oversample.b.Solver(hexagon)
    from scipy.sparse.linalg import LinearOperator, gmres

    for _iteration in range(16):
        if pause_callback is not None:
            pause_callback()
        residual = operator5.rhs(field)
        projected = projected_even(residual.ravel(), q, field.shape,
                                   oversample.b.even)
        if np.max(abs(projected)) < 2e-13:
            return field
        _values, slope = oversample.b.response(operator5.lift(field),
                                               hexagon.bias)
        precondition = solver.preconditioner(operator5.mu, slope)

        def jacobian_apply(vector):
            return operator5.derivative(vector.reshape(field.shape), slope).ravel()

        def preconditioned(vector):
            if pause_callback is not None:
                pause_callback()
            return projected_preconditioner(
                vector, q, field.shape, oversample.b.even, precondition
            )

        def action(vector):
            if pause_callback is not None:
                pause_callback()
            return projected_action(vector, q, field.shape,
                                    oversample.b.even, jacobian_apply)

        shape = (field.size, field.size)
        jacobian_operator = LinearOperator(shape, matvec=action, dtype=float)
        preconditioner = LinearOperator(shape, matvec=preconditioned,
                                        dtype=float)
        gmres_callback = None
        if pause_callback is not None:
            def gmres_callback(_residual):
                pause_callback()
        delta, status = gmres(
            jacobian_operator, -projected, M=preconditioner,
            rtol=2e-8, atol=1e-13, restart=80, maxiter=10,
            callback=gmres_callback, callback_type="pr_norm",
        )
        if status:
            raise RuntimeError(f"projected GMRES failed: {status}")
        updated = field + delta.reshape(field.shape)
        field = projected_even(updated.ravel(), q, field.shape,
                               oversample.b.even).reshape(field.shape)
    raise RuntimeError("projected Newton did not converge")


def write_array(path, field):
    if Path(path).exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, field, allow_pickle=False)


def assemble_report(rows):
    return {
        "format": "bressloff-constrained-gains-v2",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "exploratory gain comparison",
        "public_claim_level": "diagnostic only",
        "rights_status": "generated data and code only",
        "stability_claim_allowed": False,
        "branch_claim_allowed": False,
        "calibration_claim_allowed": False,
        "comparison_reference": "reports/bressloff-constrained-path.json",
        "forcing_convention": "F(u)=lambda*q; applied external input is -lambda*q",
        "reproducible_cli": "python tools/bressloff_constrained_gains.py --root . --output reports/bressloff-constrained-gains.json --replay",
        "rows": rows,
        "limits": [
            "only gains 0.025 and 0.10 are compared with gain 0.06",
            "X=0 is a forced local diagnostic",
            "no global obstruction or roll-family connection claim",
        ],
    }


def write_report(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(assemble_report(rows), indent=2,
                         allow_nan=False) + "\n"
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)


def run_online(root, output, data_root=None, injected=None):
    require_no_pause(root)
    oversample = backend() if injected is None else injected
    paths = study_paths(root, data_root)
    hexagon = oversample.b.Hexagon("even", 45, 48)
    rows = []
    for gain, raw_key, x0_key in ((0.025, "raw_025", "x0_025"),
                                  (0.10, "raw_100", "x0_100")):
        require_no_pause(root)
        raw = load_verified(paths[raw_key], RAW_DIGESTS[gain])
        operator5 = oversample.Padded(hexagon, 5 * hexagon.n, gain)
        operator7 = oversample.Padded(hexagon, 7 * hexagon.n, gain)
        registered = raw.copy()
        correction_change = 0.0
        if gain == 0.10:
            registered, _history = oversample.correct(
                operator5, oversample.b.Solver(hexagon), raw.copy()
            )
            correction_change = float(np.linalg.norm(registered - raw) /
                                     np.linalg.norm(raw))
        anchor_values, baseline5, baseline7 = check_anchor(
            oversample, hexagon, operator5, operator7, registered, gain
        )
        if gain == 0.10:
            write_array(paths["baseline_100"], registered)
        field = solve_x0(oversample, hexagon, registered, gain,
                         pause_callback=lambda: require_no_pause(root))
        write_array(paths[x0_key], field)
        source_rel = paths[raw_key].relative_to(root).as_posix()
        row = metrics(oversample, hexagon, field, registered, gain,
                      source_rel, paths[x0_key])
        row["raw_sha256"] = digest(paths[raw_key])
        row["raw_file"] = source_rel
        row["registered_baseline_sha256"] = digest(
            paths["baseline_100"] if gain == 0.10 else paths[raw_key]
        )
        row["registered_baseline_file"] = (
            reported_data_path(paths["baseline_100"])
            if gain == 0.10 else source_rel
        )
        row["registered_to_corrected_motion"] = correction_change
        if correction_change >= 1e-5:
            raise ValueError("correction motion exceeds tolerance")
        row["anchor_amplitudes"] = [float(value) for value in anchor_values]
        row["baseline_unforced_residual_5n"] = baseline5
        row["baseline_unforced_residual_7n"] = baseline7
        rows.append(row)
    write_report(output, rows)


def run_replay(root, output, data_root=None, injected=None):
    require_no_pause(root)
    oversample = backend() if injected is None else injected
    paths = study_paths(root, data_root)
    hexagon = oversample.b.Hexagon("even", 45, 48)
    rows = []
    for gain, raw_key, x0_key in ((0.025, "raw_025", "x0_025"),
                                  (0.10, "raw_100", "x0_100")):
        require_no_pause(root)
        raw = load_verified(paths[raw_key], RAW_DIGESTS[gain])
        operator5 = oversample.Padded(hexagon, 5 * hexagon.n, gain)
        operator7 = oversample.Padded(hexagon, 7 * hexagon.n, gain)
        if gain == 0.10:
            anchor = load_verified(paths["baseline_100"])
            correction_change = float(np.linalg.norm(anchor - raw) /
                                     np.linalg.norm(raw))
        else:
            anchor = raw
            correction_change = 0.0
        anchor_values, baseline5, baseline7 = check_anchor(
            oversample, hexagon, operator5, operator7, anchor, gain
        )
        field = load_verified(paths[x0_key])
        row = metrics(oversample, hexagon, field, anchor, gain,
                      paths[raw_key].relative_to(root).as_posix(),
                      paths[x0_key])
        row["raw_sha256"] = digest(paths[raw_key])
        row["raw_file"] = paths[raw_key].relative_to(root).as_posix()
        row["registered_baseline_sha256"] = digest(
            paths["baseline_100"] if gain == 0.10 else paths[raw_key]
        )
        row["registered_baseline_file"] = (
            reported_data_path(paths["baseline_100"])
            if gain == 0.10 else paths[raw_key].relative_to(root).as_posix()
        )
        row["registered_to_corrected_motion"] = correction_change
        if correction_change >= 1e-5:
            raise ValueError("correction motion exceeds tolerance")
        row["anchor_amplitudes"] = [float(value) for value in anchor_values]
        row["baseline_unforced_residual_5n"] = baseline5
        row["baseline_unforced_residual_7n"] = baseline7
        rows.append(row)
    write_report(output, rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay:
        run_replay(args.root, args.output, args.data_root)
    else:
        run_online(args.root, args.output, args.data_root)


if __name__ == "__main__":
    main()
