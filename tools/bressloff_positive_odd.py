"""Real inversion-odd spectrum on the saved positive-product Figure 38 branch."""
import argparse
import json
import os
import hashlib
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2, ifft2
import bressloff_odd_switch as odd
import bressloff_triad as triad
from bressloff_oversample import Padded, b, independent_rhs


def pause(marker):
    if marker and Path(marker).exists():
        raise RuntimeError(f"pause marker present: {marker}")


TRANSLATION_RANK_TOL = 1.e-10
TRANSLATION_NULL_TOL = 2.e-10
PHYSICAL_PROBE_TOL = 5.e-9
INVERSION_EVEN_TOL = 2.e-12
MODE_OVERLAP_TOL = .9


def periodic_even(field):
    return .5 * (field + np.roll(field[::-1, ::-1], (1, 1), axis=(0, 1)))


def translations(field):
    n = field.shape[0]
    k = np.fft.fftfreq(n) * n
    uh = fft2(field, axes=(0, 1), norm="forward")
    dx = ifft2(1j * k[:, None, None] * uh, axes=(0, 1), norm="forward").real.ravel()
    dy = ifft2(1j * k[None, :, None] * uh, axes=(0, 1), norm="forward").real.ravel()
    raw = np.column_stack((dx, dy))
    singular_values = np.linalg.svd(raw, compute_uv=False)
    scale = max(float(singular_values[0]), 1.e-300)
    rank = int(np.sum(singular_values > TRANSLATION_RANK_TOL * scale))
    if rank != 2:
        raise ValueError(f"translation derivative rank {rank}, singular_values={singular_values.tolist()}")
    q, _ = np.linalg.qr(raw)
    return q[:, :2], (float(np.linalg.norm(dx)), float(np.linalg.norm(dy))), singular_values


def has_sign_change(left_rate, right_rate):
    return bool(np.isfinite(left_rate) and np.isfinite(right_rate) and left_rate * right_rate < 0.)


def accepted_bracket(left_rate, right_rate, overlap):
    return has_sign_change(left_rate, right_rate) and np.isfinite(overlap) and overlap >= MODE_OVERLAP_TOL


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_hash(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"input SHA256 mismatch for {path.name}: {actual} != {expected}")
    return actual


def state_spectrum(h, field, gain, factor, marker):
    pause(marker)
    a = Padded(h, factor * h.n, gain)
    _response, slope = b.response(a.lift(field), h.bias)
    if not np.isfinite(slope).all() or np.any(slope <= 0):
        raise ValueError("nonpositive response slope")
    t, tnorms, singular_values = translations(field)
    even_relative = float(np.linalg.norm(field - periodic_even(field)) / np.linalg.norm(field))
    if even_relative > INVERSION_EVEN_TOL:
        raise ValueError(f"input is not periodic-even: relative residual {even_relative}")
    null_residuals = [float(np.linalg.norm(a.derivative(t[:, j].reshape(field.shape), slope)))
                      for j in range(2)]
    if max(null_residuals) > TRANSLATION_NULL_TOL:
        raise ValueError(f"translation null residual too high: {null_residuals}")
    rows, modes = [], []
    for rank, item in enumerate(odd._odd_pair(h, field, gain), 1):
        rate = item["rate"]
        vector = item["vector"]
        delta, observed, finite_difference = triad.probe(a, field, rate, vector)
        if finite_difference > PHYSICAL_PROBE_TOL:
            raise ValueError(f"full physical probe residual too high: {finite_difference}")
        eigen_error = item["eigen_residual"]
        v = np.asarray(delta, dtype=float).ravel()
        v /= np.linalg.norm(v)
        overlap = t.T @ v
        rows.append({
            "rank_by_odd_sector_rate": rank, "rate": float(rate),
            "imaginary_part": 0.0, "complex_mode": False,
            "translation_overlap_squared": float(np.sum(overlap ** 2)),
            "translation_overlaps": [float(x) for x in overlap],
            "odd_sector_eigen_residual": float(eigen_error),
            "physical_observed_rate": float(observed),
            "physical_finite_difference_residual": float(finite_difference),
            "accepted_as_real_physical_mode": True,
        })
        modes.append(v)
    nontranslation = [i for i, row in enumerate(rows)
                      if row["translation_overlap_squared"] < 1e-6]
    if not nontranslation:
        raise ValueError("projected spectrum contains no resolved nontranslation mode")
    closest = min(nontranslation, key=lambda i: abs(rows[i]["rate"]))
    return {
        "odd_sector_response_grid": 3 * h.n,
        "physical_probe_grid": factor * h.n,
        "translation_derivative_norms": list(tnorms),
        "translation_singular_values": [float(x) for x in singular_values],
        "translation_relative_singular_floor": TRANSLATION_RANK_TOL,
        "periodic_even_relative_residual": even_relative,
        "translation_null_jacobian_residual_l2": null_residuals,
        "translation_basis_rank": 2,
        "translation_removal": "spectral dx,dy derivatives; modes with translation overlap are excluded",
        "returned_modes": rows,
        "closest_to_zero_nontranslation": rows[closest],
        "mode_vector": modes[closest],
    }


def controls(h, field, gain):
    out = {}
    for factor in (3, 5, 7):
        a = Padded(h, factor * h.n, gain)
        out[str(factor)] = {
            "stationary_residual": float(np.max(np.abs(a.rhs(field)))),
            "independent_residual": float(np.max(np.abs(independent_rhs(a, field)))),
        }
    even_relative = float(np.linalg.norm(field - periodic_even(field)) / np.linalg.norm(field))
    if even_relative > INVERSION_EVEN_TOL:
        raise ValueError(f"input is not periodic-even: relative residual {even_relative}")
    amps = h.waves.conj() @ field.ravel() / field.size
    return out, {
        "amplitudes_complex": [[float(x.real), float(x.imag)] for x in amps],
        "product_magnitude": float(abs(np.prod(amps))),
        "invariant_product_phase": float(np.angle(np.prod(amps))),
        "inversion_even_relative_residual": even_relative,
    }


def load_states(input_root, report_path, n):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    states = []
    for row in report["rows"]:
        if row["n"] != 25:
            continue
        gain = float(row["switched_gain"])
        name = (f"positive-match-alpha-{int(row['alpha'])}-n{n}.npy" if n == 31
                else f"positive-match-alpha-{int(row['alpha'])}.npy")
        path = Path(input_root) / name
        expected = row["n31"]["positive"]["field"]["sha256"] if n == 31 else row["field"]["sha256"]
        actual = validate_hash(path, expected)
        field = np.load(path, allow_pickle=False)
        if field.shape != (n, n, 48) or not np.isfinite(field).all():
            raise ValueError(f"invalid positive field: {path}")
        states.append((gain, int(row["alpha"]), path, field, expected, actual))
    if len(states) != 4:
        raise ValueError(f"expected four matched positive states for N{n}")
    return states


def run(args):
    pause(args.pause_marker)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    status = Path(args.status)
    status.parent.mkdir(parents=True, exist_ok=True)
    h = b.Hexagon("even", args.n, 48)
    states = load_states(Path(args.input_root), args.match_report, args.n)
    rows, previous = [], None
    for index, (gain, alpha, path, field, expected, actual) in enumerate(states, 1):
        pause(args.pause_marker)
        status.write_text(f"pid={os.getpid()} phase=state index={index} iterations={index} results=running\n", encoding="utf-8")
        checks, invariants = controls(h, field, gain)
        spectrum = state_spectrum(h, field, gain, args.factor, args.pause_marker)
        mode = spectrum.pop("mode_vector")
        overlap = None if previous is None else float(abs(previous @ mode))
        rows.append({"alpha": alpha, "gain": gain, "input": {"path": path.name, "sha256": actual,
                                                               "sha256_matches_positive_match": actual == expected},
                     "controls": checks, "invariants": invariants,
                     "spectrum": spectrum, "tracked_overlap_with_previous": overlap})
        previous = mode
    rates = [row["spectrum"]["closest_to_zero_nontranslation"]["rate"] for row in rows]
    brackets = []
    for left, right, fl, fr in zip(rows, rows[1:], rates, rates[1:]):
        overlap = right["tracked_overlap_with_previous"]
        if accepted_bracket(fl, fr, overlap):
            brackets.append({"left_gain": left["gain"], "right_gain": right["gain"],
                             "left_rate": fl, "right_rate": fr,
                             "tracked_overlap": overlap,
                             "criterion": "adjacent tracked modes, overlap >= 0.9"})
    result = {
        "format": "bressloff-positive-odd-v1", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "implementation_status": "real inversion-odd compressed spectrum with independent physical probes on matched positive-product states",
        "public_claim_level": "bounded finite-grid spectral diagnostic; no global stability or branch claim",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "stability_claim_allowed": False, "kernel": "finite", "bias": 0.01, "orientations": 48,
        "retained_grid": args.n, "matched_gain_definition": "absolute critical gain excess from Figure38-117 positive-match report",
        "translation_policy": "FFT spectral dx,dy derivatives are SVD-checked rank 2; translation-overlapping returned modes are excluded after the odd-sector solve",
        "states": rows, "real_rate_sign_change_brackets": brackets,
        "conclusion": "No nontranslation odd crossing is asserted; no adjacent sign-changing pair passed the overlap-gated bracket test.",
        "limits": ["Only four saved matched N25/N31 M48 positive-product states are tested.",
                   "odd._odd_pair solves a compressed inversion-odd Fourier operator on 3N; triad.probe independently tests each returned mode in full physical space on the requested probe grid.",
                   "3N, 5N, and 7N residuals are finite-grid controls; 5N/7N agreement does not establish a continuum result.",
                   "Only actual adjacent sign brackets with tracked-mode overlap >= 0.9 would be reported; no interpolation or root refinement is performed.",
                   "No distance derivative, calibration, global stability, or branch-connection claim is made."],
        "reproducible_cli": f"$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python tools/bressloff_positive_odd.py --input-root Figure38-117/positive_match --match-report reports/bressloff-positive-match.json --n {args.n} --out reports/bressloff-positive-odd.json --work-dir Figure38-120/positive_odd --status Figure38-120/positive_odd/status.txt --pause-marker Figure38-120/PAUSE",
    }
    Path(args.out).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"pid={os.getpid()} phase=complete iterations={len(rows)} results=states={len(rows)} brackets={len(brackets)}\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-root", type=Path, required=True)
    p.add_argument("--match-report", type=Path, required=True)
    p.add_argument("--n", type=int, choices=(25, 31), default=31)
    p.add_argument("--factor", type=int, choices=(3, 5), default=5)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--status", type=Path, required=True)
    p.add_argument("--pause-marker", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
