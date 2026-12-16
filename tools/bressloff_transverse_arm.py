"""Exchange-parity diagnostics for the finite positive-product Figure 38 arm."""

import argparse
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2, fftshift, ifft2, ifftshift


def exchange_physical(field):
    """Apply E u[i,j,k] = u[i,(-i-j)%n,(-k)%M] exactly."""
    field = np.asarray(field)
    n, n2, m = field.shape
    if n != n2:
        raise ValueError("exchange requires a square spatial field")
    i = np.arange(n)[:, None, None]
    j = np.arange(n)[None, :, None]
    k = np.arange(m)[None, None, :]
    return field[i, (-i - j) % n, (-k) % m]


def parity_metrics(vector):
    vector = np.asarray(vector, dtype=float)
    exchanged = exchange_physical(vector)
    even = .5 * (vector + exchanged)
    odd = .5 * (vector - exchanged)
    norm = max(float(np.linalg.norm(vector)), 1.e-300)
    even_norm = float(np.linalg.norm(even))
    odd_norm = float(np.linalg.norm(odd))
    even_residual = float(np.linalg.norm(vector - exchanged) / norm)
    odd_residual = float(np.linalg.norm(vector + exchanged) / norm)
    label = "even" if even_norm >= odd_norm else "odd"
    selected = even_residual if label == "even" else odd_residual
    return {"exchange_even_residual": even_residual,
            "exchange_odd_residual": odd_residual,
            "even_share": (even_norm / norm) ** 2,
            "odd_share": (odd_norm / norm) ** 2,
            "label": label, "symmetry_residual": selected,
            "approximate_symmetry": bool(selected <= 1.e-6),
            "symmetry_flag": bool(selected > 1.e-6)}


def amplitude_projections(waves_real, vector):
    vector = np.asarray(vector, dtype=float).ravel()
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0.:
        raise ValueError("amplitude projections require a nonzero finite vector")
    projections = np.asarray(waves_real, dtype=float) @ vector / norm
    if projections.shape != (3,) or not np.isfinite(projections).all():
        raise ValueError("expected three finite amplitude projections")
    amplitude_norm = float(np.linalg.norm(projections))
    if not np.isfinite(amplitude_norm) or amplitude_norm == 0:
        raise ValueError("the three wave amplitudes define no direction")
    return projections / amplitude_norm


def centered_diagonal_leakage(spectrum):
    """Energy outside |i-j| <= N//2 in a centered spatial spectrum."""
    spectrum = np.asarray(spectrum)
    n, m = spectrum.shape[:2]
    ii = np.arange(n) - n // 2
    jj = np.arange(m) - m // 2
    outside = np.abs(ii[:, None] - jj[None, :]) > n // 2
    energy = np.abs(spectrum) ** 2
    return float(energy[outside].sum() / max(float(energy.sum()), 1.e-300))


def spectral_to_physical(vector):
    return ifft2(ifftshift(vector, axes=(0, 1)), axes=(0, 1), norm="forward").real


def physical_to_spectral(vector):
    return fftshift(fft2(vector, axes=(0, 1), norm="forward"), axes=(0, 1)).real


def block_action_exchange_commutator(block, vector):
    """||E(I+J)v-(I+J)Ev||/||v|| with centered inverse FFT before E."""
    action_v = block.action(vector)
    ev = physical_to_spectral(exchange_physical(spectral_to_physical(vector)))
    exchanged_action = physical_to_spectral(exchange_physical(spectral_to_physical(action_v)))
    return float(np.linalg.norm(exchanged_action - block.action(ev)) /
                 max(np.linalg.norm(vector), 1.e-300))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_report(states, adjacent, cli):
    return {"format": "bressloff-transverse-arm-v1",
            "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001",
            "implementation_status": "bounded exchange-parity and transverse residual diagnostic",
            "public_claim_level": "finite-grid sampled transverse mechanism diagnostic; no global stability claim",
            "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
            "stability_claim_allowed": False, "kernel": "finite", "bias": .01, "orientations": 48,
            "exchange": "E u[i,j,k] = u[i,(-i-j)%N,(-k)%M] on actual physical axes",
            "symmetry_policy": "reported parity is approximate; signed original-vector residuals and flags are retained",
            "spectral_action": "centered inverse FFT before exchange and physical probe",
            "states": states, "adjacent_cosines": adjacent,
            "conclusion": "sampled evidence only; ambiguous parity or truncation cases do not support a universal claim",
            "limits": ["The 12 N25/N31 states are discrete saved fields.",
                       "The square truncation is quantified by leakage and a Jacobian commutator, not assumed to commute.",
                       "No global stability, continuum, or branch conclusion follows."],
            "reproducible_cli": cli}


def validate_inputs(report, root):
    if report.get("format") != "bressloff-positive-even-v1":
        raise ValueError("unexpected positive-even report format")
    states = report.get("states")
    if not isinstance(states, list) or len(states) != 12:
        raise ValueError("expected exactly 12 positive-even states")
    if sum(item.get("grid") == "N25" for item in states) != 8 or sum(item.get("grid") == "N31" for item in states) != 4:
        raise ValueError("expected eight N25 and four N31 states")
    for item in states:
        if item.get("grid") not in ("N25", "N31") or not np.isfinite(item.get("gain", np.nan)):
            raise ValueError("missing or invalid state grid/rate metadata")
        if item["grid"] == "N31" and not np.isfinite(item.get("alpha", np.nan)):
            raise ValueError("missing N31 alpha metadata")
        source = item.get("source", {})
        expected = source.get("sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError("missing source hash")
        if len(item.get("spectrum", [])) < 2:
            raise ValueError("missing two measured rates")
        for mode in item["spectrum"][:2]:
            for key in ("rate", "eigen_residual", "physical_finite_difference_residual"):
                if not np.isfinite(mode.get(key, np.nan)):
                    raise ValueError(f"missing measured mode {key}")
        for multiple in ("3", "5"):
            residuals = item.get("residuals", {}).get(multiple, {})
            for key in ("stationary", "independent"):
                value = residuals.get(key, np.nan)
                if not np.isfinite(value) or value >= 1.e-8:
                    raise ValueError("field residual check failed")


def run(args):
    project_tools = Path(args.project_tools).resolve()
    sys.path.insert(0, str(project_tools))
    import bressloff_positive_even as positive
    import bressloff_oversample as oversample
    import bressloff_sectors as sectors

    report = json.loads(Path(args.positive_even_report).read_text(encoding="utf-8"))
    root = Path(args.input_base)
    validate_inputs(report, root)
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    pause_markers = [Path(args.pause_marker)] if args.pause_marker else []
    if args.pause_marker:
        pause_markers.append(Path(args.pause_marker).parent.parent / "Figure38-122" / "PAUSE")
    rows = []
    for index, item in enumerate(report["states"], 1):
        for pause in pause_markers:
            if pause.exists():
                raise RuntimeError(f"pause marker present: {pause}")
        n = 25 if item["grid"] == "N25" else 31
        source_dir = root / ("Figure38-120/odd_onset" if n == 25 else "Figure38-117/positive_match")
        source = source_dir / item["source"]["path"]
        actual = sha256(source)
        if actual != item["source"]["sha256"]:
            raise ValueError(f"input SHA256 mismatch: {source}")
        h = oversample.b.Hexagon("even", n, 48, kernel="finite", bias=.01)
        field = np.load(source, allow_pickle=False)
        if field.shape != (n, n, 48) or not np.isfinite(field).all():
            raise ValueError("source field shape or finiteness check failed")
        p3 = oversample.Padded(h, 3 * n, item["gain"])
        block = positive.Even(sectors.Field(p3, field), (0., 0.))
        modes = block.modes(4)[:2]
        mode_rows = []
        vectors = []
        p5 = oversample.Padded(h, 5 * n, item["gain"])
        slope = positive.b.response(p5.lift(field), h.bias)[1]
        for rank, (rate, eigen_residual, vector) in enumerate(modes, 1):
            delta, observed, derivative_residual = positive.probe_even(
                p5, field, rate, vector)
            analytic_residual = float(np.linalg.norm(p5.derivative(delta, slope) - rate * delta) /
                                      max(np.linalg.norm(delta), 1.e-300))
            spectrum = fftshift(fft2(delta, axes=(0, 1), norm="forward"), axes=(0, 1))
            parity = parity_metrics(delta)
            agreement = abs(rate - item["spectrum"][rank - 1]["rate"])
            if agreement >= 1.e-10 or derivative_residual >= 1.e-8 or analytic_residual >= 1.e-8:
                raise ArithmeticError("mode rate or physical residual check failed")
            mode_rows.append({"rank": rank, "rate": rate, "positive_even_rate": item["spectrum"][rank - 1]["rate"],
                              "rate_difference_from_positive_even": agreement,
                              "physical_observed_rate": observed, "eigen_residual": eigen_residual,
                              "physical_derivative_residual_5N": derivative_residual,
                              "analytic_padded_derivative_residual_5N": analytic_residual,
                              "exchange_parity": parity, "centered_support_leakage": centered_diagonal_leakage(spectrum),
                              "block_action_exchange_commutator_over_vector": block_action_exchange_commutator(block, vector),
                              "shape_difference_share": positive.shape_difference_share(h.waves.real, delta),
                              "normalized_xyz_amplitude_projections": amplitude_projections(h.waves.real, delta).tolist()})
            vectors.append(delta.ravel() / np.linalg.norm(delta))
        row = {"grid": item["grid"], "alpha": item.get("alpha"), "gain": item["gain"], "x": item["x"], "y": item["y"], "z": item["z"],
               "ratio_2x_over_y_plus_z": item["ratio_2x_over_y_plus_z"], "source": {"path": f"{source_dir.parent.name}/{source_dir.name}/{source.name}", "sha256": actual},
               "field_inversion_parity_residual": item["parity_residual"], "field_exchange_symmetry": parity_metrics(field), "field_residuals_3N": item["residuals"]["3"],
               "field_residuals_5N": item["residuals"]["5"], "modes": mode_rows, "_vectors": vectors, "_n": n}
        rows.append(row)
    adjacent = []
    for left, right in zip(rows, rows[1:]):
        previous = [positive.centered_fourier_pad(v.reshape(left["_n"], left["_n"], 48), right["_n"]).ravel()
                    for v in left["_vectors"]] if left["_n"] != right["_n"] else left["_vectors"]
        matrix = np.asarray([[abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
                              for b in right["_vectors"]] for a in previous])
        permutation = max(itertools.permutations(range(2)), key=lambda p: sum(matrix[i, p[i]] for i in range(2)))
        overlaps = [float(matrix[i, permutation[i]]) for i in range(2)]
        ambiguous = [bool(overlaps[i] < .9 or overlaps[i] - matrix[i, 1 - permutation[i]] < .02) for i in range(2)]
        values = []
        for i, j in enumerate(permutation):
            lp = left["modes"][i]["exchange_parity"]["label"]
            rp = right["modes"][j]["exchange_parity"]["label"]
            values.append({"mode_left": i + 1, "mode_right": j + 1, "left_parity": lp, "right_parity": rp,
                           "parity_condition": "same" if lp == rp else "mismatch",
                           "cosine": overlaps[i] if lp == rp else None,
                           "ambiguous": ambiguous[i]})
        adjacent.append({"left_gain": left["gain"], "right_gain": right["gain"], "modes": values})
    for row in rows:
        row.pop("_vectors"); row.pop("_n")
    cli = "python tools/bressloff_transverse_arm.py --input-base . --project-tools tools --positive-even-report reports/bressloff-positive-even.json --work-dir Figure38-123/transverse_arm --status Figure38-123/transverse_arm/status.txt --out reports/bressloff-transverse-arm.json --pause-marker Figure38-123/PAUSE"
    output = Path(args.out); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(make_report(rows, adjacent, cli), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.status:
        Path(args.status).write_text(f"complete iterations={len(rows)} results=states={len(rows)}\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-base", type=Path, required=True)
    p.add_argument("--project-tools", type=Path, required=True)
    p.add_argument("--positive-even-report", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--status", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pause-marker", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
