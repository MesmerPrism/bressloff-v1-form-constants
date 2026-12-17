"""Portable fixed-gain constrained-path study and replay CLI."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

EXPECTED_BASELINE = (
    "af71a8148a555bd56afdac284a2f36f3aa0d949ea7c5a30f9fa699d7629ceb17"
)
FRACTIONS = (1.0, 0.75, 0.5, 0.25, 0.0)
STEP_NAMES = tuple(f"small-x-step-{i:02d}.npy" for i in range(1, 5))
FIELD_SHAPE = (45, 45, 48)


def canonical_paths(root):
    """Return all canonical inputs relative to the supplied study root."""
    base = root / "Figure38-connection" / "forward-45-8.npy"
    steps = [root / "Figure38-125" / "constrained_path" / name
             for name in STEP_NAMES]
    return [base, *steps]


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def verify_digest(data, expected):
    actual = hashlib.sha256(data).hexdigest()
    if actual.lower() != expected.lower():
        raise ValueError("digest mismatch")
    return actual


def centered_inversion(field):
    indices = (-np.arange(field.shape[0])) % field.shape[0]
    return field[np.ix_(indices, indices)]


def normalized_basis(raw):
    vector = np.asarray(raw, dtype=float).ravel()
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("missing or zero mode")
    return vector / norm


def x_wave_rms(field):
    wave = np.fft.fft2(field, axes=(0, 1), norm="forward")[1, 0]
    return float(np.linalg.norm(wave) / np.sqrt(field.shape[2]))


def validate_field(field):
    if field.shape != FIELD_SHAPE:
        raise ValueError(f"wrong field shape: {field.shape}")
    if field.dtype != np.dtype("float64"):
        raise ValueError("field must be float64")
    if not np.isfinite(field).all():
        raise ValueError("field contains non-finite values")


def validate_anchor(amplitudes):
    x, y, z = amplitudes
    if not (x > 0 and x < 0.02 * min(y, z) and y > 0.15 and z > 0.15):
        raise ValueError("baseline is not the requested positive small-X arm")


def validate_step_identity(field, baseline, target):
    if target == 0 and np.array_equal(field, baseline):
        raise ValueError("zero-X step repeats the baseline array")


def pause_present(root):
    return any((root / name / "PAUSE").exists()
               for name in ("Figure38-123", "Figure38-124", "Figure38-125"))


def assembly():
    """Use the generated project's normal oversampling module import."""
    import bressloff_oversample as oversample

    hexagon = oversample.b.Hexagon("even", 45, 48)
    return (oversample, hexagon,
            oversample.Padded(hexagon, 225, 0.06),
            oversample.Padded(hexagon, 315, 0.06))


def load_field(path):
    field = np.load(path, allow_pickle=False)
    validate_field(field)
    return field


def replay(root, output):
    if pause_present(root):
        raise RuntimeError("PAUSE present")

    paths = canonical_paths(root)
    baseline_path = paths[0]
    if digest(baseline_path) != EXPECTED_BASELINE:
        raise ValueError("baseline digest mismatch")

    baseline = load_field(baseline_path)
    oversample, hexagon, operator5, operator7 = assembly()
    raw = hexagon.waves.real[0].ravel()
    q = normalized_basis(raw)
    qscale = baseline.size / np.linalg.norm(raw)
    baseline_amplitudes = np.asarray(
        hexagon.waves.real @ baseline.ravel() / baseline.size, dtype=float
    )
    validate_anchor(baseline_amplitudes)

    baseline_residual5 = float(np.max(abs(operator5.rhs(baseline))))
    baseline_residual7 = float(
        np.max(abs(oversample.independent_rhs(operator7, baseline)))
    )
    if baseline_residual5 > 1e-12 or baseline_residual7 > 1e-12:
        raise ValueError("baseline unforced residual exceeds tolerance")

    rows = []
    previous = None
    for index, (fraction, path) in enumerate(zip(FRACTIONS, paths)):
        if pause_present(root):
            raise RuntimeError("PAUSE appeared")
        field = baseline if index == 0 else load_field(path)
        target = float(baseline_amplitudes[0] * fraction)
        amplitudes = np.asarray(
            hexagon.waves.real @ field.ravel() / field.size, dtype=float
        )
        actual_x = float(amplitudes[0])
        error = float(abs(actual_x - target))
        if index > 0:
            validate_step_identity(field, baseline, target)
        if error > 1e-12:
            raise ValueError("prescribed X target mismatch")
        if not (amplitudes[1] > 0.15 and amplitudes[2] > 0.15):
            raise ValueError("Y/Z positivity guard failed")
        if actual_x < -1e-12 or actual_x >= 0.02 * min(amplitudes[1:]):
            raise ValueError("small-X arm guard failed")

        response5 = operator5.rhs(field)
        lam = float(np.dot(response5.ravel(), q))
        response7 = oversample.independent_rhs(operator7, field)
        forced5 = float(np.max(abs(response5 - lam * q.reshape(field.shape))))
        forced7 = float(np.max(abs(response7 - lam * q.reshape(field.shape))))
        inversion = float(np.max(abs(centered_inversion(field) - field)))
        continuity = None if previous is None else float(
            np.linalg.norm(field - previous) / np.linalg.norm(previous)
        )
        diagnostics = (forced5, forced7, inversion, x_wave_rms(field),
                       float(np.linalg.norm(amplitudes)), lam)
        if not np.isfinite(diagnostics).all() or (
                continuity is not None and not np.isfinite(continuity)):
            raise ValueError("non-finite diagnostic")
        if forced5 >= 1e-12 or forced7 >= 1e-12 or inversion >= 1e-12:
            raise ValueError("residual or inversion guard failed")
        if continuity is not None and continuity >= 0.01:
            raise ValueError("continuity guard failed")

        rows.append({
            "fraction": fraction,
            "target_x": target,
            "actual_x": actual_x,
            "x_error": error,
            "input_file": path.relative_to(root).as_posix(),
            "sha256": digest(path),
            "shape": list(field.shape),
            "dtype": str(field.dtype),
            "amplitudes": [float(value) for value in amplitudes],
            "forcing_lambda": lam,
            "forcing_lambda_x": lam * np.linalg.norm(raw) / field.size,
            "full_x_wave_rms": diagnostics[3],
            "critical_projection_rms": diagnostics[4],
            "unforced_residual_5n": float(np.max(abs(response5))),
            "forced_residual_5n": forced5,
            "unforced_residual_7n": float(np.max(abs(response7))),
            "forced_residual_7n": forced7,
            "inversion_mismatch": inversion,
            "neighbor_relative_change": continuity,
            "phase": "centered physical inversion",
        })
        previous = field

    result = {
        "format": "bressloff-constrained-path-v2",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "exploratory round 1.25 constrained-path replay",
        "public_claim_level": "diagnostic only",
        "rights_status": "generated data and code only",
        "stability_claim_allowed": False,
        "branch_claim_allowed": False,
        "calibration_claim_allowed": False,
        "reproducible_cli": (
            "python tools/bressloff_constrained_path.py --study-root . "
            "--out reports/bressloff-constrained-path.json --replay"
        ),
        "gain": 0.06,
        "excess_gain": 0.06,
        "critical_q": float(hexagon.c["critical_q"]),
        "mu": float(operator5.mu),
        "orientations": hexagon.m,
        "bias": 0.01,
        "oversampling": [5, 7],
        "q_normalization": "q=waves.real[0]/norm(waves.real[0]); lambda=dot(F,q)",
        "qscale": qscale,
        "baseline_unforced_residual_5n": baseline_residual5,
        "baseline_unforced_residual_7n": baseline_residual7,
        "rows": rows,
        "limits": [
            "zero critical projection does not remove the whole X wave",
            "unforced residual is nonzero for constrained states",
            "local feasibility is not a global obstruction or connection proof",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")


def online_solve(root, output):
    """Solve without overwriting any pre-existing canonical array."""
    from scipy.sparse.linalg import LinearOperator, gmres

    paths = canonical_paths(root)
    baseline = load_field(paths[0])
    if digest(paths[0]) != EXPECTED_BASELINE:
        raise ValueError("baseline digest mismatch")
    oversample, hexagon, operator5, _operator7 = assembly()
    raw = hexagon.waves.real[0].ravel()
    q = normalized_basis(raw)
    qscale = baseline.size / np.linalg.norm(raw)
    amplitudes = hexagon.waves.real @ baseline.ravel() / baseline.size
    validate_anchor(amplitudes)
    baseline_residual5 = float(np.max(abs(operator5.rhs(baseline))))
    baseline_residual7 = float(
        np.max(abs(oversample.independent_rhs(_operator7, baseline)))
    )
    if baseline_residual5 > 1e-12 or baseline_residual7 > 1e-12:
        raise ValueError("baseline unforced residual exceeds tolerance")
    field = baseline.copy()
    lam = 0.0
    for fraction, path in zip(FRACTIONS[1:], paths[1:]):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        target = float(amplitudes[0] * fraction)
        for _iteration in range(14):
            if pause_present(root):
                raise RuntimeError("PAUSE appeared")
            residual = operator5.rhs(field) - lam * q.reshape(field.shape)
            current_x = float(hexagon.waves.real[0] @ field.ravel() / field.size)
            rhs = np.r_[-residual.ravel(), qscale * (target - current_x)]
            if np.max(abs(rhs)) < 2e-14:
                break
            _response, slope = oversample.b.response(
                operator5.lift(field), hexagon.bias
            )

            def action(vector):
                delta = oversample.b.even(vector[:-1].reshape(field.shape))
                return np.r_[
                    operator5.derivative(delta, slope).ravel() - vector[-1] * q,
                    qscale * (hexagon.waves.real[0] @ delta.ravel() / field.size),
                ]

            jacobian = LinearOperator((field.size + 1,) * 2,
                                      matvec=action, dtype=float)
            delta, status = gmres(jacobian, rhs, rtol=2e-7, atol=1e-13,
                                  restart=100, maxiter=30)
            if status:
                raise RuntimeError(f"GMRES failed: {status}")
            field = oversample.b.even(
                field + delta[:-1].reshape(field.shape)
            )
            lam += float(delta[-1])
        else:
            raise RuntimeError("Newton did not converge")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, field, allow_pickle=False)
    replay(root, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay:
        replay(args.study_root, args.out)
    else:
        online_solve(args.study_root, args.out)


if __name__ == "__main__":
    main()
