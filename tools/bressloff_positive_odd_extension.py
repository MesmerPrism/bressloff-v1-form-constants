"""Finite-grid higher-gain odd-sector continuation on the positive X>Y arm."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2, fftshift, ifft2, ifftshift

import bressloff_connection as connection
import bressloff_odd_switch as odd_switch
import bressloff_triad as triad
from bressloff_oversample import Padded, b, independent_rhs

TRANSLATION_RANK_TOL = 1e-10
TRANSLATION_NULL_TOL = 2e-10
PHYSICAL_PROBE_TOL = 5e-9
INVERSION_EVEN_TOL = 2e-12
MODE_OVERLAP_TOL = 0.9
RESIDUAL_TOL = 1e-12
QUOTIENT_NORM_FLOOR = 1e-4


def pause(marker):
    markers = marker if isinstance(marker, (list, tuple)) else (marker,)
    for item in markers:
        if item and Path(item).exists():
            raise RuntimeError(f"pause marker present: {item}")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def centered_fourier_pad(field, n):
    field = np.asarray(field, dtype=float)
    if field.ndim != 3 or field.shape[0] != field.shape[1]:
        raise ValueError("expected square three-dimensional field")
    if field.shape[0] == n:
        return field.copy()
    old = field.shape[0]
    keep = min(old, n)
    source = fftshift(fft2(field, axes=(0, 1), norm="forward"), axes=(0, 1))
    target = np.zeros((n, n, field.shape[2]), dtype=complex)
    a = old // 2 - keep // 2
    c = n // 2 - keep // 2
    target[c:c + keep, c:c + keep] = source[a:a + keep, a:a + keep]
    return ifft2(ifftshift(target, axes=(0, 1)), axes=(0, 1), norm="forward").real


def periodic_even(field):
    return 0.5 * (field + np.roll(field[::-1, ::-1], (1, 1), axis=(0, 1)))


def even_residual(field):
    return float(np.linalg.norm(field - periodic_even(field)) / max(np.linalg.norm(field), 1e-300))


def accepted_bracket(left, right, overlap):
    return bool(np.isfinite(left) and np.isfinite(right) and left * right < 0 and
                np.isfinite(overlap) and overlap >= MODE_OVERLAP_TOL)


def exchange_physical(field):
    field = np.asarray(field, dtype=float)
    if field.ndim != 3 or field.shape[0] != field.shape[1]:
        raise ValueError("exchange requires a square physical field")
    n, m = field.shape[0], field.shape[2]
    out = np.empty_like(field)
    for i in range(n):
        for j in range(n):
            out[i, j] = field[i, (-i - j) % n, (-np.arange(m)) % m]
    return out


def exchange_correlation(vector):
    vector = np.asarray(vector, dtype=float)
    exchanged = exchange_physical(vector)
    denominator = float(np.sum(vector * vector))
    if denominator <= 0 or not np.isfinite(denominator):
        raise ValueError("exchange correlation requires a finite nonzero vector")
    return float(np.sum(vector * exchanged) / denominator)


def best_assignment(previous, current):
    previous = np.asarray(previous, dtype=float)
    current = np.asarray(current, dtype=float)
    if previous.ndim != 2 or current.shape != previous.shape or previous.shape[0] != 2:
        raise ValueError("two-by-two mode assignment required")
    left = previous / np.linalg.norm(previous, axis=1, keepdims=True)
    right = current / np.linalg.norm(current, axis=1, keepdims=True)
    matrix = np.abs(left @ right.T)
    candidates = [(p, [float(matrix[i, p[i]]) for i in range(2)])
                  for p in itertools.permutations(range(2))]
    permutation, overlaps = max(candidates, key=lambda item: sum(item[1]))
    return {"permutation": list(permutation), "overlaps": overlaps,
            "overlap_matrix": matrix.tolist(), "threshold": MODE_OVERLAP_TOL,
            "accepted": bool(min(overlaps) >= MODE_OVERLAP_TOL)}


def guard_positive_even(field, amplitudes, product_phase):
    if not np.isfinite(field).all() or even_residual(field) > INVERSION_EVEN_TOL:
        raise ValueError("roll capture or non-even field detected")
    amps = np.asarray(amplitudes, dtype=float)
    if amps.size != 3 or not (amps[0] > amps[1] > 0 and amps[2] > 0):
        raise ValueError("positive X>Y arm guard failed")
    if abs(float(product_phase)) >= 1e-8:
        raise ValueError("positive product phase guard failed")


def translations(field):
    n = field.shape[0]
    k = np.fft.fftfreq(n) * n
    spectrum = fft2(field, axes=(0, 1), norm="forward")
    dx = ifft2(1j * k[:, None, None] * spectrum, axes=(0, 1), norm="forward").real.ravel()
    dy = ifft2(1j * k[None, :, None] * spectrum, axes=(0, 1), norm="forward").real.ravel()
    raw = np.column_stack((dx, dy))
    singular = np.linalg.svd(raw, compute_uv=False)
    if int(np.sum(singular > TRANSLATION_RANK_TOL * singular[0])) != 2:
        raise ValueError("translation derivative rank is not two")
    q, _ = np.linalg.qr(raw)
    return q[:, :2], singular


def quotient_vector(delta, basis):
    raw = np.asarray(delta, dtype=float).ravel()
    norm = float(np.linalg.norm(raw))
    if not np.isfinite(norm) or norm == 0:
        raise ArithmeticError("invalid physical perturbation")
    unit = raw / norm
    overlaps = basis.T @ unit
    quotient = unit - basis @ overlaps
    fraction = float(np.linalg.norm(quotient))
    if not np.isfinite(fraction) or fraction < QUOTIENT_NORM_FLOOR:
        raise ArithmeticError("odd mode is nearly pure translation")
    return unit, norm, overlaps, quotient / fraction, fraction


def odd_state(h, field, gain, marker):
    pause(marker)
    checks = {}
    for multiple in (3, 5):
        padded = Padded(h, multiple * h.n, gain)
        checks[str(multiple)] = {
            "stationary_residual": float(np.max(abs(padded.rhs(field)))),
            "independent_residual": float(np.max(abs(independent_rhs(padded, field)))),
        }
    if any(v >= RESIDUAL_TOL for row in checks.values() for v in row.values()):
        raise ArithmeticError("3N/5N residual acceptance failed")
    amps = h.waves.conj() @ field.ravel() / field.size
    product = np.prod(amps)
    real_amps = h.waves.real @ field.ravel() / field.size
    phase = float(np.angle(product))
    guard_positive_even(field, real_amps, phase)
    basis, singular = translations(field)
    padded = Padded(h, 3 * h.n, gain)
    _, slope = b.response(padded.lift(field), h.bias)
    nulls = [float(np.linalg.norm(padded.derivative(basis[:, i].reshape(field.shape), slope))) for i in range(2)]
    if max(nulls) >= TRANSLATION_NULL_TOL:
        raise ArithmeticError("translation null check failed")
    modes = []
    probe5 = Padded(h, 5 * h.n, gain)
    _, slope5 = b.response(probe5.lift(field), h.bias)
    for rank, item in enumerate(odd_switch._odd_pair(h, field, gain), 1):
        delta, observed, defect = triad.probe(probe5, field, item["rate"], item["vector"])
        if not np.isfinite(defect) or defect >= PHYSICAL_PROBE_TOL:
            raise ArithmeticError("5N odd probe failed")
        _, raw_norm, original_overlap, vector, fraction = quotient_vector(delta, basis)
        overlap = basis.T @ vector
        derivative = probe5.derivative(vector.reshape(field.shape), slope5).ravel()
        projected_derivative = derivative - basis @ (basis.T @ derivative)
        quotient_residual = float(np.linalg.norm(projected_derivative - item["rate"] * vector))
        if not (quotient_residual < 1e-10 and item["eigen_residual"] < 1e-10):
            raise ArithmeticError("odd eigenpair fails the translation quotient check")
        modes.append({"rank_by_odd_sector_rate": rank, "rate": float(item["rate"]),
                      "absolute_translation_overlaps": [float(abs(x)) for x in original_overlap],
                      "quotient_translation_overlaps": [float(abs(x)) for x in overlap],
                      "translation_overlap_squared": float(np.sum(overlap ** 2)),
                      "odd_sector_quotient_residual": float(item["eigen_residual"]),
                      "full_5n_projected_quotient_eigen_residual": quotient_residual,
                      "raw_physical_norm": raw_norm, "quotient_norm": fraction * raw_norm,
                      "retained_norm_fraction": fraction,
                      "physical_observed_rate_5n": float(observed),
                      "rate_difference_observed_minus_odd": float(abs(observed - item["rate"])),
                      "physical_finite_difference_residual_5n": float(defect),
                      "exchange_correlation": exchange_correlation(vector.reshape(field.shape)),
                      "accepted_as_real_physical_mode": True, "_vector": vector})
    return {"controls": checks, "invariants": {
        "amplitudes_complex": [[float(x.real), float(x.imag)] for x in amps],
        "amplitudes_real": [float(x) for x in real_amps],
        "product_magnitude": float(abs(product)), "product_phase": phase,
        "inversion_even_relative_residual": even_residual(field)},
        "translation_singular_values": [float(x) for x in singular],
        "translation_null_jacobian_residual_l2": nulls,
        "translation_basis_rank": 2, "returned_modes": modes}


def run(args):
    pause(args.pause_marker)
    base = Path(args.study_root)
    out = Path(args.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    status = Path(args.status) if args.status else out / "status.txt"
    status.parent.mkdir(parents=True, exist_ok=True)
    source = base / "Figure38-117" / "positive_match" / "positive-match-alpha-10-n31.npy"
    expected = "7bc30b0d058fd57a69ce4e2eef12a453b9aeb95882fab7ce10c683a11917ddef"
    actual = sha256(source)
    if actual != expected:
        raise ValueError("seed SHA256 mismatch; possible swapped source")
    seed31 = np.load(source, allow_pickle=False)
    h = b.Hexagon("even", 45, 48)
    gain0 = 0.017199455747998037
    field = centered_fourier_pad(seed31, 45)
    corrector = connection.Corrector(h)
    rows = []
    targets = [gain0, 0.02, 0.03, 0.04, 0.05, 0.06]
    previous_vectors = None
    previous_gain = None
    previous_field = None
    identity_rates = [[], []]
    for index, gain in enumerate(targets, 1):
        pause(args.pause_marker)
        status.write_text(f"pid={os.getpid()} phase=state index={index} target={gain:.12g} results=running\n", encoding="utf-8")
        field = corrector.correct(field, gain)
        measured = odd_state(h, field, gain, args.pause_marker)
        modes = measured.pop("returned_modes")
        vectors = [row.pop("_vector") for row in modes]
        assignment = None if previous_vectors is None else best_assignment(previous_vectors, np.asarray(vectors))
        if assignment is None:
            permutation = [0, 1]
            overlaps = [None, None]
        else:
            permutation = assignment["permutation"]
            overlaps = assignment["overlaps"]
        identity_modes = []
        for identity, rank_index in enumerate(permutation):
            mode = dict(modes[rank_index])
            mode["identity"] = identity + 1
            mode["rank_at_state"] = rank_index + 1
            mode["overlap_with_previous_identity"] = overlaps[identity]
            identity_modes.append(mode)
            identity_rates[identity].append(float(mode["rate"]))
        row = {"target_excess_gain": float(gain), "gain_step_from_previous": None if previous_gain is None else float(gain - previous_gain),
               "secant_field_relative_change": None if previous_field is None else float(np.linalg.norm(field - previous_field) / np.linalg.norm(previous_field)),
               "input": {"path": f"Figure38-123/positive_odd_extension/positive-odd-n45-gain-{gain:.6f}.npy"},
               **measured, "returned_modes": modes, "identity_modes": identity_modes,
               "mode_assignment": assignment,
               "rates_by_identity": [float(mode["rate"]) for mode in identity_modes]}
        path = out / f"positive-odd-n45-gain-{gain:.6f}.npy"
        np.save(path, field, allow_pickle=False)
        row["input"]["sha256"] = sha256(path)
        row["input"]["shape"] = list(field.shape)
        rows.append(row)
        previous_vectors = np.asarray([vectors[index] for index in permutation])
        previous_field = field.copy()
        previous_gain = gain
    brackets = []
    for identity in range(2):
        for i in range(len(rows) - 1):
            left, right = identity_rates[identity][i:i + 2]
            overlap = rows[i + 1]["identity_modes"][identity]["overlap_with_previous_identity"]
            if accepted_bracket(left, right, overlap):
                brackets.append({"identity": identity + 1, "left_gain": rows[i]["target_excess_gain"],
                                 "right_gain": rows[i + 1]["target_excess_gain"], "left_rate": left,
                                 "right_rate": right, "tracked_overlap": overlap,
                                 "overlap_threshold": MODE_OVERLAP_TOL})
    exchange_by_rank = [[float(m["exchange_correlation"]) for m in sorted(s["identity_modes"], key=lambda x: x["rank_at_state"])] for s in rows]
    exchange_swap_verified = bool(exchange_by_rank and all(pair[0] > 0 and pair[1] < 0 for pair in exchange_by_rank[:2]) and
                                   all(pair[0] < 0 and pair[1] > 0 for pair in exchange_by_rank[2:]))
    if any(not row["mode_assignment"]["accepted"] for row in rows[1:]):
        raise ArithmeticError("ambiguous odd-mode assignment")
    conclusion = ("No identity-tracked inversion-odd rate changed sign across an adjacent accepted state pair; the finite sampled data do not support an inversion-breaking branch bracket."
                  if not brackets else "Identity-tracked inversion-odd rate brackets were found; these finite sampled brackets require follow-up and do not establish a branch.")
    report = {"format": "bressloff-positive-odd-extension-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "bounded corrected N45 higher-gain odd-sector diagnostic",
              "public_claim_level": "finite-grid sampled diagnostic; no global branch or connection claim",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
              "stability_claim_allowed": False, "branch_claim_allowed": False, "finite_grid_only": True,
              "kind": "positive inversion-even stationary arm with inversion-odd probes", "orientations": 48,
              "retained_grid": 45, "seed": {"path": "Figure38-117/positive_match/positive-match-alpha-10-n31.npy", "sha256": actual},
              "correction": "centered Fourier padding N31 to N45 followed by equal-gain Newton correction",
              "continuation_gains": targets, "states": rows, "identity_rate_sequences": identity_rates,
              "real_rate_sign_change_brackets": brackets,
              "exchange_correlation_convention": "R u[i,j,k]=u[i,(-i-j)%N,(-k)%M]",
              "exchange_correlation_by_rank": exchange_by_rank,
              "exchange_sign_swap_verified": exchange_swap_verified,
              "conclusion": conclusion,
              "limits": ["Only the saved N31 seed and five corrected N45 target gains are tested.",
                         "3N and 5N residuals and 5N probes are finite-grid controls; no continuum claim follows.",
                         "The two returned odd modes are tracked by maximum-sum one-to-one assignment in the physical translation quotient, anchored on the first state.",
                         "Adjacent sign brackets are reported separately by identity and require finite rates and tracked overlap at least 0.9; no interpolation or root refinement is performed."],
              "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python tools/bressloff_positive_odd_extension.py --study-root . --work-dir Figure38-123/positive_odd_extension --out reports/bressloff-positive-odd-extension.json --pause-marker Figure38-122/PAUSE --pause-marker Figure38-123/PAUSE"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"pid={os.getpid()} phase=complete iterations={len(rows)} results=states={len(rows)} brackets={len(brackets)}\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--status", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path, action="append", required=True)
    run(parser.parse_args())
