"""Reusable loader for the translated, inversion-even Figure 38 path.

This module deliberately performs no residual production run.  It owns only
provenance checks, the common-shift/parity transformation, and quartic-path
assembly for later studies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

import bressloff_midpoint_parity as parity
from bressloff_midpoint_tube import (
    CARDINAL, NODE_T, bind_segment, check_pause,
    derivative_envelope, eval_polynomial, interpolate_coefficients,
    memory_guard, response_derivative_envelopes, sha256,
    subinterval_envelopes,
)
from bressloff_midpoint_bernstein import interpolate_residual
from bressloff_oversample import Padded

N, M = 45, 72
PARITY_NORMALIZED_SHA256 = "43db978bc7a2b21c6b52ce17c1def99c00ddf831feffd7c9d0834aab04acc63e"
FIELD_HASHES = tuple(parity.FIELD_HASHES)


def normalized_sha256(path: Path) -> str:
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def _report_path(root: Path, argument: str | Path) -> Path:
    path = Path(argument)
    return path if path.is_absolute() else Path(root) / path


def _verify_field(path: Path, expected_hash: str) -> np.ndarray:
    actual = sha256(path)
    if actual != expected_hash:
        raise ValueError(f"field hash mismatch: {path}")
    field = np.load(path, allow_pickle=False)
    if field.shape != (N, N, M) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid field: {path}")
    return field


def load_even_path(root=".", segment_report="reports/bressloff-midpoint-segment.json",
                   parity_report="reports/bressloff-midpoint-parity.json", pause=(),
                   parity_module=parity):
    """Load five exact central-shift/inversion-averaged fields and coefficients.

    The returned mapping is intentionally solver-neutral and contains the
    affine gain map, node coordinates, transformed fields, and power-basis
    coefficients.  ``root`` follows the release layout: fields are under
    ``Figure38-125/midpoint_segment``.
    """
    root = Path(root).resolve()
    markers = tuple(Path(p) for p in pause) + tuple(root / f"Figure38-{i}" / "PAUSE" for i in (123, 124, 125))
    memory_guard("even path loader")
    check_pause(markers)
    parity_path = _report_path(root, parity_report)
    if normalized_sha256(parity_path) != PARITY_NORMALIZED_SHA256:
        raise ValueError("parity report normalized LF digest mismatch")
    parity_data = json.loads(parity_path.read_text(encoding="utf-8"))
    if parity_data["inputs"]["ascending_field_hashes"] != list(FIELD_HASHES):
        raise ValueError("parity field hash contract mismatch")
    shift = np.asarray(parity_data["common_shift"]["shift"], dtype=float)
    if not np.array_equal(shift, np.asarray(parity_module.common_shift_from_phases(
            parity_data["common_shift"]["p"], parity_data["common_shift"]["q"]))):
        raise ValueError("parity shift is not the central Y,Z phase shift")

    segment_path = _report_path(root, segment_report)
    segment_report_data = json.loads(segment_path.read_text(encoding="utf-8"))
    directory = root / "Figure38-125" / "midpoint_segment"
    metadata = [json.loads((directory / f"ascending-{i:02d}.json").read_text(encoding="utf-8")) for i in range(5)]
    raw, hashes = [], []
    for i, expected_hash in enumerate(FIELD_HASHES):
        check_pause(markers)
        path = directory / f"ascending-{i:02d}.npy"
        field = _verify_field(path, expected_hash)
        if metadata[i] != segment_report_data["end_a_trace"][i]:
            raise ValueError("field sidecar does not match segment report")
        raw.append(field); hashes.append(expected_hash)
    # Bind through the shared tube contract, including its normalized segment digest.
    bind_segment(segment_path.read_bytes(), metadata)
    raw = np.stack(raw)
    from bressloff_branch_angular import angular_hexagon
    h = angular_hexagon(N, M)
    central_amplitudes = parity_module.amplitudes(h, raw[2])
    actual_phase_shift = np.asarray(parity_module.common_shift_from_phases(
        float(np.angle(central_amplitudes[1])), float(np.angle(central_amplitudes[2]))))
    if not np.allclose(actual_phase_shift, shift, rtol=0.0, atol=1e-13):
        raise ValueError("parity shift does not match central field Y,Z phases")
    shifted = np.stack([parity_module.fourier_shift(field, shift) for field in raw])
    fields = np.stack([parity_module.inversion_average(field) for field in shifted])
    if any(np.max(np.abs(field - parity_module.inversion(field))) != 0.0 for field in fields):
        raise ArithmeticError("inversion average is not exact in floating-point representation")
    gains = np.asarray([float(row["gain"]) for row in metadata])
    if not np.all(np.diff(gains) > 0) or not np.allclose(gains, np.linspace(gains[0], gains[-1], 5), rtol=0, atol=1e-15):
        raise ValueError("gains are not the required affine five-point grid")
    return {"fields": fields, "raw_fields": raw, "shifted_fields": shifted,
            "coefficients": interpolate_coefficients(fields), "gains": gains,
            "node_t": np.asarray(NODE_T, dtype=float), "gain_slope": float((gains[-1] - gains[0]) / 4.0),
            "common_shift": shift, "central_yz_amplitudes": central_amplitudes,
            "field_hashes": tuple(hashes),
            "parity_report": parity_data, "parity_report_path": parity_path,
            "segment_report_path": segment_path, "pause_markers": markers,
            "cardinal": CARDINAL, "h": h}


def field_at(path, t):
    """Evaluate a loaded path mapping at affine node coordinate ``t``."""
    return np.asarray(eval_polynomial(path["coefficients"], float(t)))


def gain_at(path, t):
    """Evaluate the affine gain mapping used by the five-node path."""
    return float(path["gains"][2] + path["gain_slope"] * float(t))


def _residual_metrics(value):
    return {"max_abs": float(np.max(np.abs(value))),
            "rms": float(np.sqrt(np.mean(value * value)))}


def _parity_metrics(value):
    return parity.parity_metrics(value)


def compute_report(path, verify_eighth_points=False):
    """Restore the full conditional residual computation on a loaded path."""
    markers = path["pause_markers"]
    h = path["h"]
    fields = path["fields"]
    gains = path["gains"]
    coefficients = path["coefficients"]
    memory_guard("production computation")
    check_pause(markers)
    mu0 = float(h.c["critical_mu"] * (1.0 + gains[2]))
    mu_slope = float(h.c["critical_mu"] * (gains[-1] - gains[0]) / 4.0)
    gain_slope = float((gains[-1] - gains[0]) / 4.0)
    response_bounds = response_derivative_envelopes(h.bias)
    bound = derivative_envelope(coefficients, mu0, mu_slope, h, response_bounds, markers)

    nodal, parity_rows, max_node_difference = [], [], 0.0
    for index, (field, gain) in enumerate(zip(fields, gains)):
        check_pause(markers); memory_guard("nodal residual")
        t = float(NODE_T[index]); interpolated = eval_polynomial(coefficients, t)
        max_node_difference = max(max_node_difference, float(np.max(np.abs(interpolated - field))))
        actual_gain = gain_at(path, t)
        residual = Padded(h, 3 * h.n, actual_gain).rhs(interpolated)
        nodal.append({"t": t, "gain": actual_gain, "stored_gain": float(gain),
                      "gain_roundoff_difference": actual_gain - float(gain),
                      "field_sha256": path["field_hashes"][index],
                      "residual_max_abs": float(np.max(np.abs(residual))),
                      "residual_rms": float(np.sqrt(np.mean(residual * residual)))})
        parity_rows.append({"field": _parity_metrics(interpolated),
                            "stationary_residual": _parity_metrics(residual),
                            "stationary_residual_even_defect": float(np.max(np.abs(residual - parity.inversion(residual))))})

    half = []
    for t in (-1.5, -0.5, 0.5, 1.5):
        check_pause(markers); memory_guard("half-step residual")
        value = eval_polynomial(coefficients, t); gain = gain_at(path, t)
        residual = Padded(h, 3 * h.n, gain).rhs(value)
        half.append({"t": float(t), "gain": gain, "residual_max_abs": float(np.max(np.abs(residual))),
                     "residual_rms": float(np.sqrt(np.mean(residual * residual)))})

    lebesgue, product, intervals = subinterval_envelopes()
    refined = interpolate_residual(
        lambda t: (check_pause(markers), memory_guard("refined residual"),
                   Padded(h, 3 * h.n, gain_at(path, t)).rhs(field_at(path, t)))[-1],
        bound["F5_rms_bound"], compact=True, verify_eighth_points=verify_eighth_points)
    interpolation_bound = lebesgue * max(row["residual_rms"] for row in nodal) + product * bound["F5_rms_bound"] / 120.0
    probes = []
    rng = np.random.default_rng(38)
    from bressloff_oversample import b
    for index, (field, gain) in enumerate(zip(fields, gains)):
        check_pause(markers); memory_guard("even operator probe")
        probe = parity.inversion_average(rng.standard_normal(field.shape))
        op = Padded(h, 3 * h.n, float(gain))
        _, slope = b.response(op.lift(field), h.bias)
        action = op.derivative(probe, slope)
        probes.append({"index": index, "probe_even_defect_max": float(np.max(np.abs(probe - parity.inversion(probe)))),
                       "action_even_defect_max": float(np.max(np.abs(action - parity.inversion(action))))})
    parity_half = path["parity_report"].get("half_steps", [])
    crosscheck = []
    for index, row in enumerate(half):
        if index < len(parity_half):
            ref = parity_half[index].get("residual_inversion_averaged_3N", parity_half[index]["residual_shifted_3N"])
            crosscheck.append({"t": row["t"], "even_path_rms": row["residual_rms"], "parity_report_rms": ref["rms"]})
    return {
        "format": "bressloff-midpoint-even-path-v2", "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "implementation_status": "conditional finite-grid quartic residual estimate",
        "public_claim_level": "finite-grid diagnostic only", "rights_status": "generated code and study data only",
        "continuity_claim_allowed": False, "existence_claim_allowed": False, "connection_claim_allowed": False,
        "stability_claim_allowed": False, "calibration_claim_allowed": False,
        "false_flags": {"existence": False, "continuity": False, "connection": False, "certified_solution": False,
                        "translation_equivariance_assumed": False},
        "parameters": {"n": N, "m": M, "bias": h.bias, "node_t": NODE_T.tolist(), "gains": gains.tolist(),
                       "critical_mu": float(h.c["critical_mu"]), "mu_affine_slope": mu_slope,
                       "gain_affine_slope": gain_slope, "padded_grid": 3 * N, "threads": 1, "max_process_mib": 400.0},
        "inputs": [{"path": f"Figure38-125/midpoint_segment/ascending-{i:02d}.npy", "sha256": path["field_hashes"][i],
                    "gain": float(gains[i])} for i in range(5)],
        "pinned_segment_report": {"path": "reports/bressloff-midpoint-segment.json", "sha256": normalized_sha256(path["segment_report_path"]), "lf_normalized": True},
        "authoritative_parity_report": {"path": "reports/bressloff-midpoint-parity.json", "normalized_lf_sha256": normalized_sha256(path["parity_report_path"]),
                                         "common_shift": path["common_shift"].tolist(), "central_yz_amplitudes": [[float(v.real), float(v.imag)] for v in path["central_yz_amplitudes"]]},
        "nodal_residuals_3N": nodal, "half_step_residuals_3N": half,
        "stationary_residual_parity": parity_rows, "linear_even_probe": probes,
        "parity_report_half_step_crosscheck": crosscheck,
        "finite_operator_symmetry": {"conditional": True, "statement": "If K is even, finite convolution commutes with inversion; numerical checks are conditional and finite precision."},
        "interpolant_node_max_abs_difference": max_node_difference,
        "bound": {**bound, "lift_projection_contractive_rms": True, "lagrange_lebesgue_upper": lebesgue,
                  "nodal_product_upper": product, "bernstein_subintervals": intervals,
                  "interpolation_rms_upper": float(interpolation_bound),
                  "bound_method": "nodal RMS times exact Bernstein cardinal envelope plus product-times lifted componentwise analytic fifth derivative envelope"},
        "refined_bernstein_bound": refined,
        "claims": {"conditional_all_gain_residual_estimate": True, "actual_connection": False,
                   "existence": False, "continuity": False, "crossing": False},
        "verification": {"roundoff_nodal_max": max(row["residual_max_abs"] for row in nodal),
                         "half_step_max_rms": max(row["residual_rms"] for row in half),
                         "refined_max_bound": refined["max_bound"]},
        "reproducible_cli": "python tools/bressloff_midpoint_even_path.py --root . --segment-report reports/bressloff-midpoint-segment.json --parity-report reports/bressloff-midpoint-parity.json --out reports/bressloff-midpoint-even-path.json" + (" --verify-eighth-points" if verify_eighth_points else ""),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--segment-report", required=True)
    parser.add_argument("--parity-report", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pause", nargs="*", default=[])
    parser.add_argument("--verify-eighth-points", action="store_true")
    args = parser.parse_args()
    path = load_even_path(args.root, args.segment_report, args.parity_report, args.pause)
    report = compute_report(path, args.verify_eighth_points)
    output = Path(args.out)
    if not output.is_absolute(): output = Path(args.root) / output
    output.parent.mkdir(parents=True, exist_ok=True)
    check_pause(path["pause_markers"])
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
