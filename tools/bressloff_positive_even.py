"""Bounded inversion-even rates on the positive-product X>Y Figure 38 arm."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from scipy.sparse.linalg import LinearOperator, eigs

import bressloff_annulus as annulus
import bressloff_connection as cn
import bressloff_oversample as oversample
import bressloff_sectors as sectors
from bressloff_oversample import Padded, b, independent_rhs

MODE_OVERLAP_TOL = .9
PARITY_TOL = 2.e-12
PROBE_TOL = 5.e-9


def pause(marker):
    if marker and Path(marker).exists():
        raise RuntimeError(f"pause marker present: {marker}")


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


def periodic_even(field):
    return .5 * (field + np.roll(field[::-1, ::-1], (1, 1), axis=(0, 1)))


def periodic_even_residual(field):
    return float(np.linalg.norm(field - periodic_even(field)) / max(np.linalg.norm(field), 1.e-300))


def shape_difference_share(waves_real, delta):
    """Return the four-mode shape share used by the independent shape check."""
    delta = np.asarray(delta, dtype=float).ravel()
    amps = np.asarray(waves_real, dtype=float) @ delta
    denominator = delta.size * np.sum(delta ** 2)
    if not np.isfinite(denominator) or denominator <= 0.:
        raise ValueError("shape share requires a nonzero finite physical mode")
    return float(2. * np.sum((amps - amps.mean()) ** 2) / denominator)


def validate_shape_crosscheck(crosscheck, measured_rate, rate_tolerance=1.e-10,
                              residual_tolerance=1.e-9):
    required = ("rate", "eigen_residual", "finite_difference_residual", "difference_share")
    if any(key not in crosscheck or not np.isfinite(crosscheck[key]) for key in required):
        raise ValueError("incomplete or nonfinite independent shape check")
    rate_difference = abs(float(crosscheck["rate"]) - float(measured_rate))
    if rate_difference >= rate_tolerance:
        raise ValueError(f"independent shape rate mismatch: {rate_difference}")
    if crosscheck["eigen_residual"] >= residual_tolerance or crosscheck["finite_difference_residual"] >= residual_tolerance:
        raise ValueError("independent shape residual too high")
    return rate_difference


def has_sign_change(left, right):
    return bool(np.isfinite(left) and np.isfinite(right) and left * right < 0.)


def accepted_bracket(left, right, overlap):
    return has_sign_change(left, right) and np.isfinite(overlap) and overlap >= MODE_OVERLAP_TOL


def match_mode(previous, candidates):
    previous = np.asarray(previous, dtype=float).ravel()
    norms = [abs(float(previous @ np.asarray(candidate).ravel())) /
             (np.linalg.norm(previous) * np.linalg.norm(candidate)) for candidate in candidates]
    if not norms:
        raise ValueError("no candidate modes")
    return int(np.argmax(norms))


def match_modes(previous, current, previous_n=None, current_n=None, m=48, ambiguity_gap=.02):
    """Maximize one-to-one phase-invariant overlap for all four modes."""
    if len(previous) != 4 or len(current) != 4:
        raise ValueError("four modes are required")
    left = [np.asarray(value, dtype=float) for value in previous]
    right = [np.asarray(value, dtype=float) for value in current]
    if previous_n is not None and current_n is not None:
        left = [centered_fourier_pad(value.reshape(previous_n, previous_n, m), current_n).ravel()
                for value in left]
    left = [value / np.linalg.norm(value) for value in left]
    right = [value / np.linalg.norm(value) for value in right]
    matrix = np.asarray([[abs(float(a @ b)) for b in right] for a in left])
    permutation = max(itertools.permutations(range(4)), key=lambda p: sum(matrix[i, p[i]] for i in range(4)))
    overlaps = [float(matrix[i, permutation[i]]) for i in range(4)]
    ambiguous = []
    for i, chosen in enumerate(permutation):
        alternatives = sorted((float(matrix[i, j]) for j in range(4) if j != chosen), reverse=True)
        ambiguous.append(bool(overlaps[i] < MODE_OVERLAP_TOL or
                              overlaps[i] - alternatives[0] < ambiguity_gap))
    return {"permutation": list(permutation), "overlaps": overlaps, "ambiguous": ambiguous,
            "overlap_matrix": matrix.tolist()}


def centered_fourier_pad(field, n):
    """Change resolution by centered Fourier padding, preserving physical shape."""
    field = np.asarray(field, dtype=float)
    if field.shape[0] == n:
        return field.copy()
    spectrum = fftshift(fft2(field, axes=(0, 1), norm="forward"), axes=(0, 1))
    out = np.zeros((n, n, field.shape[2]), dtype=complex)
    old = field.shape[0]
    keep = min(old, n)
    a, bnd = old // 2 - keep // 2, old // 2 - keep // 2 + keep
    c, d = n // 2 - keep // 2, n // 2 - keep // 2 + keep
    out[c:d, c:d] = spectrum[a:bnd, a:bnd]
    return ifft2(ifftshift(out, axes=(0, 1)), axes=(0, 1), norm="forward").real


class Even(annulus.Compression):
    """Centered inversion-even compression with the two translations removed."""
    def action(self, vector):
        vector = np.asarray(vector).reshape(self.shape)
        even = .5 * (vector + vector[::-1, ::-1])
        result = super().action(even)
        return .5 * (result + result[::-1, ::-1])

    def modes(self, count=4):
        size = int(np.prod(self.shape))
        matrix = LinearOperator((size, size), matvec=lambda z: self.action(z).ravel(), dtype=float)
        values, vectors = eigs(matrix, k=count, which="LR", ncv=max(24, 4 * count + 8),
                               tol=2.e-11, maxiter=220,
                               v0=np.random.default_rng(42).standard_normal(size))
        order = np.argsort(values.real)[::-1]
        output = []
        for index in order:
            value = values[index]
            vector = vectors[:, index].real
            vector /= np.linalg.norm(vector)
            error = float(np.linalg.norm(matrix @ vector - value.real * vector))
            if abs(value.imag) > 1.e-11 or error >= 1.e-8 or value.real <= 0:
                raise ArithmeticError((value, error))
            output.append((float(value.real - 1.), error, vector.reshape(self.shape)))
        return output


def probe_even(a, field, rate, vector):
    delta = ifft2(ifftshift(vector, axes=(0, 1)), axes=(0, 1), norm="forward").real
    step = 2.e-4 / max(abs(delta).max(), 1.e-300)

    def diff(t):
        return (independent_rhs(a, field + t * delta) - independent_rhs(a, field - t * delta)) / (2 * t)

    rhs = (4 * diff(step / 2) - diff(step)) / 3
    observed = float(np.sum(delta * rhs) / np.sum(delta ** 2))
    defect = float(np.linalg.norm(rhs - rate * delta) / np.linalg.norm(delta))
    return delta, observed, defect


def load_report(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_rows(odd_report, positive_report):
    onset = load_report(odd_report)
    matched = load_report(positive_report)
    n25 = []
    for row in onset["rows"]:
        if row["field_shape"] == [25, 25, 48] and row["source_kind"] == "generated_n25":
            n25.append((float(row["x"]), float(row["gain"]), row["input"], row["field_hash"]))
    n31 = []
    for row in matched["rows"]:
        if row["n"] == 25:
            n31_row = row["n31"]["positive"]["field"]
            n31.append((float(row["alpha"]), float(row["switched_gain"]), n31_row["path"], n31_row["sha256"]))
    n25.sort(key=lambda item: item[1])
    n31.sort(key=lambda item: item[1])
    if len(n25) != 8:
        raise ValueError(f"expected 8 N25 measured fields, found {len(n25)}")
    if len(n31) != 4:
        raise ValueError(f"expected four N31 measured fields, found {len(n31)}")
    gains = [item[1] for item in n25 + n31]
    if len({round(gain, 15) for gain in gains}) != 12:
        raise ValueError("measured gains are not 12 distinct values")
    return n25, n31


def state_row(h, field, gain, source, expected, pause_marker):
    pause(pause_marker)
    if field.shape != (h.n, h.n, h.m) or not np.isfinite(field).all():
        raise ValueError("invalid field shape or nonfinite values")
    pads = {}
    for multiple in (3, 5):
        pad = Padded(h, multiple * h.n, gain)
        pads[str(multiple)] = {"stationary": float(np.max(abs(pad.rhs(field)))),
                               "independent": float(np.max(abs(independent_rhs(pad, field))))}
    amps = h.waves.conj() @ field.ravel() / field.size
    product = np.prod(amps)
    parity = periodic_even_residual(field)
    ratio = float(2 * amps[0].real / (amps[1].real + amps[2].real))
    if not (parity < PARITY_TOL and amps[0].real > amps[1].real and abs(product) > 1.e-12 and
            abs(np.angle(product)) < 1.e-8 and all(v < 2.e-12 for p in pads.values() for v in p.values())):
        raise ArithmeticError("field controls failed")
    spectrum_pad = Padded(h, 3 * h.n, gain)
    block = Even(sectors.Field(spectrum_pad, field), (0., 0.))
    probe_pad = Padded(h, 5 * h.n, gain)
    independent_shape = cn.shape(spectrum_pad, field)
    modes = block.modes(4)
    shape_rate_difference = validate_shape_crosscheck(independent_shape, modes[0][0])
    rows = []
    vectors = []
    for rank, (rate, error, vector) in enumerate(modes, 1):
        delta, observed, defect = probe_even(probe_pad, field, rate, vector)
        if defect >= PROBE_TOL:
            raise ArithmeticError(f"physical probe residual too high: {defect}")
        rows.append({"rank_by_even_sector_rate": rank, "rate": rate, "physical_observed_rate": observed,
                     "eigen_residual": error, "physical_finite_difference_residual": defect,
                     "shape_difference_share": shape_difference_share(h.waves.real, delta),
                     "inversion_even_leak": periodic_even_residual(delta),
                     "accepted_as_real_physical_mode": True})
        vectors.append(delta.ravel() / np.linalg.norm(delta))
    return {"gain": gain, "x": float(amps[0].real), "y": float(amps[1].real), "z": float(amps[2].real),
            "ratio_2x_over_y_plus_z": ratio, "product_magnitude": float(abs(product)),
            "product_phase": float(np.angle(product)), "parity_residual": parity, "residuals": pads,
            "spectrum": rows, "spectrum_grid": 3 * h.n, "probe_grid": 5 * h.n,
            "independent_shape_crosscheck": {**independent_shape,
                                              "rate_difference_from_measured_first_mode": shape_rate_difference},
            "source": {"path": Path(source).name,
            "sha256": validate_hash(source, expected), "expected_sha256": expected}, "_vectors": vectors,
            "n": h.n}


def run(args):
    pause(args.pause_marker)
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    status = Path(args.status); status.parent.mkdir(parents=True, exist_ok=True)
    n25_rows, n31_rows = source_rows(args.odd_report, args.positive_report)
    base = Path(args.input_base)
    rows = []
    for index, (x, gain, name, expected) in enumerate(n25_rows, 1):
        pause(args.pause_marker)
        status.write_text(f"pid={os.getpid()} phase=n25 index={index} iterations={index} results=running\n", encoding="utf-8")
        path = base / "Figure38-120" / "odd_onset" / name
        row = state_row(oversample.b.Hexagon("even", 25, 48), np.load(path, allow_pickle=False), gain,
                        path, expected, args.pause_marker)
        row.update(grid="N25", x_target=x)
        rows.append(row)
    for index, (alpha, gain, name, expected) in enumerate(n31_rows, 1):
        pause(args.pause_marker)
        status.write_text(f"pid={os.getpid()} phase=n31 index={index} iterations={len(rows)+1} results=running\n", encoding="utf-8")
        path = base / "Figure38-117" / "positive_match" / name
        row = state_row(oversample.b.Hexagon("even", 31, 48), np.load(path, allow_pickle=False), gain,
                        path, expected, args.pause_marker)
        row.update(grid="N31", alpha=alpha)
        rows.append(row)
    previous_vectors = rows[0]["_vectors"]
    previous_n = rows[0]["n"]
    previous_rates = [item["rate"] for item in rows[0]["spectrum"]]
    rows[0]["tracked_rates"] = previous_rates
    rows[0]["tracked_overlaps_with_previous"] = None
    rows[0]["mode_matching"] = None
    for row in rows:
        if row is rows[0]:
            continue
        matching = match_modes(previous_vectors, row["_vectors"], previous_n, row["n"])
        row["mode_matching"] = {key: value for key, value in matching.items() if key != "overlap_matrix"}
        row["mode_overlap_matrix_with_previous"] = matching["overlap_matrix"]
        row["tracked_overlaps_with_previous"] = matching["overlaps"]
        row["tracked_rates"] = [row["spectrum"][index]["rate"] for index in matching["permutation"]]
        previous_vectors = [row["_vectors"][index] for index in matching["permutation"]]
        previous_n = row["n"]
        previous_rates = row["tracked_rates"]
    brackets = []
    for left, right in zip(rows, rows[1:]):
        for mode, (rate_left, rate_right, overlap, ambiguous) in enumerate(zip(
                left["tracked_rates"], right["tracked_rates"],
                right["tracked_overlaps_with_previous"], right["mode_matching"]["ambiguous"]), 1):
            if not ambiguous and accepted_bracket(rate_left, rate_right, overlap):
                brackets.append({"mode": mode, "left_gain": left["gain"], "right_gain": right["gain"],
                                 "left_rate": rate_left, "right_rate": rate_right,
                                 "tracked_overlap": overlap})
    for row in rows:
        row.pop("_vectors", None)
        row.pop("n", None)
    tracked_first_rates = [row["tracked_rates"][0] for row in rows]
    measured_sign = ("positive" if all(rate > 0. for rate in tracked_first_rates)
                     else "negative" if all(rate < 0. for rate in tracked_first_rates)
                     else "mixed")
    grid_counts = {grid: sum(row["grid"] == grid for row in rows) for grid in ("N25", "N31")}
    gains = [row["gain"] for row in rows]
    rate_range = [min(tracked_first_rates), max(tracked_first_rates)]
    gain_range = [min(gains), max(gains)]
    shape_rate_differences = [row["independent_shape_crosscheck"]["rate_difference_from_measured_first_mode"]
                              for row in rows]
    report = {"format": "bressloff-positive-even-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "bounded inversion-even four-rate diagnostic with independent physical probes",
              "public_claim_level": "finite-grid sampled evidence; no global branch or stability claim",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
              "stability_claim_allowed": False, "kernel": "finite", "bias": .01, "orientations": 48,
              "parity": "inversion-even", "translation_policy": "inversion-even sector is separated from translation-odd directions; shape modes are tracked by normalized overlap",
              "mode_tracking": {"modes_per_state": 4, "matching": "maximum-sum one-to-one permutation",
                                "phase_invariant": True, "cross_resolution": "centered Fourier padding then unit normalization",
                                "overlap_threshold": MODE_OVERLAP_TOL, "ambiguous_gap": .02},
              "sample_counts": grid_counts, "unique_gain_count": len(set(gains)),
              "gain_range": gain_range,
              "key_finding": {"description": "the independently cross-checked first tracked inversion-even mode across the measured states",
                              "tracked_mode": 1, "sign": measured_sign, "rate_range": rate_range,
                              "sample_count": len(rows), "shape_crosscheck_max_rate_difference": max(shape_rate_differences),
                              "interpretation": "amplification on these measured samples only"},
              "states": rows, "real_rate_sign_change_brackets": brackets,
              "conclusion": f"The independently cross-checked first tracked mode has measured sign {measured_sign} over the reported gain range; this is sampled evidence only, not a full stability result or global branch claim.",
              "limits": ["Eight N25 and four N31 measured fields are finite samples, not a continuous branch.",
                         "Four leading compressed rates are not a complete spectrum; separated amplitude modes are not identified by eigenvalue order alone.",
                         "Centered Fourier padding is used only for cross-resolution shape overlap.",
                         "3N stationary and independent 5N residuals and 5N physical probes are finite-model controls; no continuum or global stability claim follows."],
              "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python tools/bressloff_positive_even.py --input-base $FIGURE38_BASE --odd-report reports/bressloff-odd-onset.json --positive-report reports/bressloff-positive-match.json --work-dir $FIGURE38_BASE/Figure38-122/positive_even --status $FIGURE38_BASE/Figure38-122/positive_even/status.txt --out reports/bressloff-positive-even.json --pause-marker $FIGURE38_BASE/Figure38-122/PAUSE"}
    def json_default(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"not JSON serializable: {type(value).__name__}")
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False, default=json_default) + "\n", encoding="utf-8")
    status.write_text(f"pid={os.getpid()} phase=complete iterations={len(rows)} results=states={len(rows)} brackets={len(brackets)}\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-base", type=Path, required=True)
    parser.add_argument("--odd-report", type=Path, required=True)
    parser.add_argument("--positive-report", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
