"""Conditional all-gain residual tube for the five RAW Figure 38 fields.

This module performs no continuation or Newton solve.  It interpolates the five
stored N45/M72 fields by the explicit degree-four polynomial in ``t=-2..2``.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

N, M = 45, 72
NODE_T = np.arange(-2.0, 3.0)
BIAS = 0.01
MAX_RSS_MIB = 400.0
RUNTIME_RESERVE_MIB = 3328.0
# The three-channel lift needs only one process budget and an extra margin.
MIN_FREE_MIB = RUNTIME_RESERVE_MIB + MAX_RSS_MIB + 256


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def available_memory_mib():
    if sys.platform == "win32":
        class State(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                        ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                        ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                        ("extended", ctypes.c_ulonglong)]
        state = State(); state.length = ctypes.sizeof(State)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            return state.available / (1024.0 * 1024.0)
    if sys.platform.startswith("linux"):
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / 1024.0
    raise RuntimeError("cannot determine available memory")


def memory_guard(label, minimum=MIN_FREE_MIB):
    value = available_memory_mib()
    if rss_mib() > MAX_RSS_MIB:
        raise MemoryError(f"{label}: process peak exceeded {MAX_RSS_MIB} MiB")
    if value < minimum:
        raise MemoryError(f"{label}: {value:.1f} MiB < {minimum:.1f} MiB")
    return float(value)


def rss_mib():
    if sys.platform == "win32":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("page_faults", ctypes.c_ulong),
                        ("peak", ctypes.c_size_t), ("current", ctypes.c_size_t),
                        ("quota_peak_paged", ctypes.c_size_t), ("quota_paged", ctypes.c_size_t),
                        ("quota_peak_nonpaged", ctypes.c_size_t), ("quota_nonpaged", ctypes.c_size_t),
                        ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]
        counters = Counters(); counters.cb = ctypes.sizeof(Counters)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi.GetProcessMemoryInfo
        psapi.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        psapi.restype = ctypes.c_int
        if not psapi(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise RuntimeError("could not query process RSS")
        return counters.peak / (1024.0 * 1024.0)
    return float(Path("/proc/self/status").read_text().split("VmHWM:")[1].split()[0]) / 1024.0


def check_pause(markers):
    present = [str(Path(x)) for x in markers if Path(x).exists()]
    if present:
        raise RuntimeError("pause marker present: " + ", ".join(present))


def lagrange_coefficients(nodes=NODE_T):
    coeff = []
    for i, node in enumerate(nodes):
        poly = np.array([1.0])
        den = 1.0
        for j, other in enumerate(nodes):
            if i == j: continue
            poly = np.convolve(poly, np.array([-other, 1.0]))
            den *= node - other
        coeff.append(poly / den)
    return np.asarray(coeff)


CARDINAL = lagrange_coefficients()


def interpolate_coefficients(fields):
    """Return power-basis coefficients, low degree first, for each field."""
    return np.einsum("ik,iabc->kabc", CARDINAL, fields, optimize=True)


def eval_polynomial(coefficients, t):
    result = np.zeros_like(coefficients[0])
    for row in coefficients[::-1]:
        result = result * t + row
    return result


def derivative_coefficients(coefficients, order):
    result = np.asarray(coefficients)
    for _ in range(order):
        shape = (result.shape[0] - 1,) + (1,) * (result.ndim - 1)
        result = np.arange(1, result.shape[0]).reshape(shape) * result[1:]
    return result


def cardinal_abs_sum(t):
    return float(np.sum(np.abs(np.array([np.polyval(p[::-1], t) for p in CARDINAL]))))


def product_abs(t):
    return float(abs(np.prod(t - NODE_T)))


def _power_to_unit_interval(coefficients, left, right):
    base = np.array([left, right - left])
    result = np.array([0.0])
    power = np.array([1.0])
    for coefficient in np.asarray(coefficients):
        result = np.polynomial.polynomial.polyadd(result, coefficient * power)
        power = np.polynomial.polynomial.polymul(power, base)
    return result


def bernstein_abs_bound(coefficients, left, right, degree=None):
    """Upper bound for |p| on [left,right] from power-to-Bernstein conversion."""
    power = _power_to_unit_interval(coefficients, left, right)
    degree = max(len(power) - 1, degree or 0)
    power = np.pad(power, (0, degree + 1 - len(power)))
    values = []
    for k in range(degree + 1):
        values.append(sum(power[j] * math.comb(k, j) / math.comb(degree, j)
                          for j in range(k + 1)))
    return float(max(abs(x) for x in values))


def subinterval_envelopes():
    intervals = [(-2.0 + i, -1.0 + i) for i in range(4)]
    cardinal_values = []
    for left, right in intervals:
        per_basis = []
        for i in range(5):
            power = _power_to_unit_interval(CARDINAL[i], left, right)
            power = np.pad(power, (0, 5 - len(power)))
            per_basis.append([sum(power[j] * math.comb(k, j) / math.comb(4, j)
                                  for j in range(k + 1)) for k in range(5)])
        cardinal_values.append(max(sum(abs(per_basis[i][k]) for i in range(5)) for k in range(5)))
    cardinal = max(cardinal_values)
    product_coeff = np.polynomial.polynomial.polyfromroots(NODE_T)
    product = max(bernstein_abs_bound(product_coeff, a, b, 5) for a, b in intervals)
    return float(cardinal), float(product), intervals


def response_derivative_envelopes(bias=BIAS, order=5):
    """Global shifted-response derivative bounds for orders 1 through 5.

    With y=tanh(x-atanh(bias)), f^(k)=(1-y^2)P_k(y)/(1-bias^2),
    P_1=1, and P_(k+1)=(1-y^2)P_k'-2yP_k.  Since |y|<=1, the
    coefficient absolute sum is a valid global bound.
    """
    if order != 5:
        raise ValueError("the diagnostic requires derivative orders 1 through 5")
    poly = np.array([1.0])  # P_1=1; f^(k)=(1-y^2)P_k/(1-bias^2)
    coefficient_sums = []
    for _ in range(order):
        coefficient_sums.append(float(np.sum(np.abs(poly))))
        deriv = np.arange(1, len(poly)) * poly[1:]
        next_poly = np.zeros(max(len(deriv) + 2, len(poly) + 1))
        next_poly[:len(deriv)] += deriv
        next_poly[2:len(deriv) + 2] -= deriv
        next_poly[1:len(poly) + 1] -= 2.0 * poly
        poly = next_poly
    expected = np.array([1, 2, 8, 40, 256], dtype=float)
    if not np.array_equal(np.asarray(coefficient_sums), expected):
        raise ArithmeticError(f"shifted response coefficient sums mismatch: {coefficient_sums}")
    return (expected / (1.0 - bias * bias)).tolist()


def operator_bound(h):
    local_norm = float(np.linalg.norm(h.local, 2))
    diagonal = float(np.max(np.abs(h.diag)))
    return local_norm + diagonal, local_norm, diagonal


def combine_derivative_bounds(operator_norm, mu0, mu_slope, rms5, rms4):
    max_abs_mu = float(mu0 + 2.0 * abs(mu_slope))
    return float(operator_norm * (max_abs_mu * rms5 + 5.0 * abs(mu_slope) * rms4)), max_abs_mu


def lifted_rms_denominator(n, m):
    return (3 * n) ** 2 * m


def lifted_derivative_envelopes(lifted, intervals):
    """Componentwise Bernstein envelopes of lifted q derivatives."""
    result = [None] + [np.zeros_like(lifted[0]) for _ in range(5)]
    for left, right in intervals:
        width = right - left
        for order in range(1, 6):
            degree = 4 - order
            if degree < 0:
                continue
            power = [np.zeros_like(lifted[0]) for _ in range(degree + 1)]
            for source_degree in range(order, 5):
                j = source_degree - order
                factor = math.factorial(source_degree) / math.factorial(j)
                for k in range(j + 1):
                    power[k] += factor * math.comb(j, k) * left ** (j - k) * width ** k * lifted[source_degree]
            bernstein = []
            for k in range(degree + 1):
                value = np.zeros_like(lifted[0])
                for j in range(k + 1):
                    value += power[j] * math.comb(k, j) / math.comb(degree, j)
                bernstein.append(np.abs(value))
            envelope = np.maximum.reduce(bernstein)
            result[order] = np.maximum(result[order], envelope)
    return result


def bind_segment(raw, metadata, digest="dfa28ee750a58143253dba4c4c15b65a0782d21ccfe9172644fb61e6b7f39f99"):
    observed = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if observed != digest:
        raise ValueError("unexpected segment report digest")
    report = json.loads(raw)
    if report["end_a_trace"] != metadata:
        raise ValueError("sidecars differ from ascending trace")
    return report, observed


def lift_block(h, value, start, stop):
    """Spatial lifting acts independently on each orientation."""
    from types import SimpleNamespace
    from bressloff_oversample import Padded
    subset = SimpleNamespace(n=h.n, m=stop-start, c=h.c)
    return Padded(subset, 3 * h.n, 0).lift(value[:, :, start:stop])


def derivative_envelope(coefficients, mu0, mu_slope, h, response_bounds, pause=(), block_size=3):
    """Bound ||F^(5)||_RMS after 3N lifting, componentwise then RMS."""
    squares5 = 0.0
    squares4 = 0.0
    block_records = []
    for start in range(0, h.m, block_size):
        check_pause(pause)
        memory_guard("derivative block", RUNTIME_RESERVE_MIB)
        stop = min(start + block_size, h.m)
        lifted = [lift_block(h, v, start, stop) for v in coefficients]
        qder = lifted_derivative_envelopes(lifted, [(-2.0 + i, -1.0 + i) for i in range(4)])

        bells = {(0, 0): np.ones_like(qder[1])}
        for n in range(1, 6):
            bells[n, 0] = np.zeros_like(qder[1])
            for k in range(1, n + 1):
                bells[n, k] = sum(
                    math.comb(n - 1, r - 1) * qder[r] * bells[n - r, k - 1]
                    for r in range(1, n - k + 2)
                )
        composed5 = sum(response_bounds[k - 1] * bells[5, k] for k in range(1, 6))
        composed4 = sum(response_bounds[k - 1] * bells[4, k] for k in range(1, 5))
        squares5 += float(np.sum(composed5 * composed5))
        squares4 += float(np.sum(composed4 * composed4))
        block_records.append({"orientation_start": start, "orientation_stop": stop,
                              "F5_componentwise_max": float(np.max(composed5)),
                              "F4_componentwise_max": float(np.max(composed4))})
    denominator = lifted_rms_denominator(h.n, h.m)
    rms5 = math.sqrt(squares5 / denominator)
    rms4 = math.sqrt(squares4 / denominator)
    op, local_norm, diagonal = operator_bound(h)
    bound, max_abs_mu = combine_derivative_bounds(op, mu0, mu_slope, rms5, rms4)
    return {"lifted_componentwise_F5_rms": rms5, "lifted_componentwise_F4_rms": rms4,
            "operator_norm_bound": op, "kernel_local_spectral_norm": local_norm,
            "kernel_diagonal_abs_max": diagonal, "response_derivative_bounds": response_bounds,
            "max_abs_mu": max_abs_mu, "F5_rms_bound": float(bound), "orientation_blocks": block_records}


def run(args):
    memory_guard("startup preflight")
    check_pause(args.pause)
    study = Path(args.study_root).resolve()
    data_dir = study / "Figure38-125" / "midpoint_segment"
    paths = [data_dir / f"ascending-{i:02d}.npy" for i in range(5)]
    metas = [data_dir / f"ascending-{i:02d}.json" for i in range(5)]
    hashes = [sha256(p) for p in paths]
    expected = [json.loads(p.read_text(encoding="utf-8")) for p in metas]
    segment_path = Path(args.segment_report)
    if not segment_path.is_absolute():
        segment_path = study / segment_path
    segment_report, segment_report_sha = bind_segment(segment_path.read_bytes(), expected)
    if segment_report.get("format") != "bressloff-midpoint-segment-v2":
        raise ValueError("unexpected segment report format")
    if any(m.get("direction") != "ascending" or m.get("index") != i for i, m in enumerate(expected)):
        raise ValueError("ascending sidecar ordering mismatch")
    gains = np.array([float(m["gain"]) for m in expected])
    if not np.all(np.diff(gains) > 0) or not np.allclose(gains, np.linspace(gains[0], gains[-1], 5), rtol=0, atol=1e-15):
        raise ValueError("gains are not the exact affine five-point grid")
    check_pause(args.pause)
    memory_guard("array boundary")
    fields = np.stack([np.load(p, allow_pickle=False) for p in paths])
    if fields.shape != (5, N, N, M) or fields.dtype != np.float64 or not np.isfinite(fields).all():
        raise ValueError(f"unexpected RAW field array {fields.shape} {fields.dtype}")
    if any(m.get("field_sha256") != digest for m, digest in zip(expected, hashes)):
        raise ValueError("sidecar field hash mismatch")
    check_pause(args.pause)
    sys.path.insert(0, str(Path(args.repo_root).resolve() / "tools"))
    import bressloff_branch_angular as branch
    from bressloff_oversample import Padded, b
    h = branch.angular_hexagon(N, M)
    if h.bias != BIAS or h.c.get("kind") != "even" or h.c.get("kernel") != "finite":
        raise ValueError("actual h family or bias mismatch")
    probe = np.array([-.37, 0.0, .41])
    expected_response = np.tanh(probe) / (1.0 - h.bias * np.tanh(probe))
    response_value, response_slope = b.response(probe, h.bias)
    if not np.allclose(response_value, expected_response, rtol=0.0, atol=1e-15):
        raise ValueError("b.response formula mismatch")
    if not np.isfinite(np.arctanh(h.bias)) or not np.isfinite(response_slope).all():
        raise ValueError("invalid bias-shift response domain")
    coeff = interpolate_coefficients(fields)
    t_half = np.array([-1.5, -.5, .5, 1.5])
    mu0 = float(h.c["critical_mu"] * (1.0 + gains[2]))
    mu_slope = float(h.c["critical_mu"] * (gains[-1] - gains[0]) / 4.0)
    rb = response_derivative_envelopes(h.bias)
    bound = derivative_envelope(coeff, mu0, mu_slope, h, rb, args.pause)
    nodal = []
    interpolant_node_differences = []
    gain_slope = float((gains[-1] - gains[0]) / 4.0)
    for i, (field, gain) in enumerate(zip(fields, gains)):
        check_pause(args.pause)
        memory_guard("nodal residual", RUNTIME_RESERVE_MIB)
        t = float(NODE_T[i])
        interpolated = eval_polynomial(coeff, t)
        interpolant_node_differences.append(float(np.max(np.abs(interpolated - field))))
        affine_gain = float(gains[2] + gain_slope * t)
        residual = Padded(h, 3 * N, affine_gain).rhs(interpolated)
        nodal.append({"t": t, "gain": affine_gain, "stored_gain": float(gain),
                      "gain_roundoff_difference": affine_gain - float(gain), "field_sha256": hashes[i],
                      "residual_max_abs": float(np.max(np.abs(residual))),
                      "residual_rms": float(np.sqrt(np.mean(residual * residual)))})
    half = []
    for t in t_half:
        check_pause(args.pause)
        memory_guard("half-step residual", RUNTIME_RESERVE_MIB)
        u = eval_polynomial(coeff, float(t))
        gain = float(gains[2] + gain_slope * t)
        residual = Padded(h, 3 * N, gain).rhs(u)
        half.append({"t": float(t), "gain": gain, "residual_max_abs": float(np.max(np.abs(residual))),
                     "residual_rms": float(np.sqrt(np.mean(residual * residual)))})
    lebesgue_max, product_max, intervals = subinterval_envelopes()
    interpolation_bound = lebesgue_max * max(x["residual_rms"] for x in nodal) + product_max * bound["F5_rms_bound"] / math.factorial(5)
    report = {"format": "bressloff-midpoint-tube-v1", "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001", "implementation_status": "conditional finite-grid quartic residual estimate",
              "public_claim_level": "finite-grid diagnostic only", "rights_status": "generated code and study data only",
              "continuity_claim_allowed": False, "existence_claim_allowed": False, "connection_claim_allowed": False,
              "stability_claim_allowed": False, "calibration_claim_allowed": False,
              "parameters": {"n": N, "m": M, "bias": h.bias, "node_t": NODE_T.tolist(), "gains": gains.tolist(),
                             "critical_mu": float(h.c["critical_mu"]), "mu_affine_slope": mu_slope,
                             "gain_affine_slope": gain_slope, "response": "b.response",
                             "padded_grid": 3 * N, "threads": 1, "max_process_mib": MAX_RSS_MIB},
              "inputs": [{"path": f"Figure38-125/midpoint_segment/ascending-{i:02d}.npy", "sha256": hashes[i],
                          "gain": float(gains[i]), "metadata": expected[i]} for i in range(5)],
              "pinned_segment_report": {"path": "reports/bressloff-midpoint-segment.json",
                                         "sha256": segment_report_sha, "format": segment_report["format"],
                                         "lf_normalized": True},
              "actual_h_checks": {"kind": h.c["kind"], "kernel": h.c["kernel"], "bias": h.bias,
                                  "bias_atanh_shift": float(np.arctanh(h.bias)), "response_verified": True,
                                  "response_formula": "tanh(x)/(1-bias*tanh(x))", "critical_mu": float(h.c["critical_mu"])},
              "alias_discretization_assumptions": {"retained_shape": [N, N, M], "padded_response_shape": [3 * N, 3 * N, M],
                                                     "odd_spatial_grid_projection_contractive": True,
                                                     "angular_aliasing_control": "existing 3N padded response evaluation; M72 unchanged",
                                                     "no_phase_shift_or_new_solve": True},
              "nodal_residuals_3N": nodal, "half_step_residuals_3N": half,
              "interpolant_node_max_abs_difference": max(interpolant_node_differences),
              "bound": {**bound, "lift_projection_contractive_rms": True,
                        "lagrange_lebesgue_upper": lebesgue_max, "nodal_product_upper": product_max,
                        "bernstein_subintervals": intervals, "interpolation_rms_upper": float(interpolation_bound),
                        "bound_method": "nodal RMS times exact Bernstein cardinal envelope plus product-times lifted componentwise analytic fifth derivative envelope"},
              "claims": {"conditional_all_gain_residual_estimate": True, "actual_connection": False, "existence": False,
                         "continuity": False, "crossing": False},
              "verification": {"roundoff_nodal_max": max(x["residual_max_abs"] for x in nodal),
                               "half_step_max_rms": max(x["residual_rms"] for x in half)},
              "reproducible_cli": "python tools/bressloff_midpoint_tube.py --repo-root . --study-root . --segment-report reports/bressloff-midpoint-segment.json --out reports/bressloff-midpoint-tube.json --pause Figure38-123/PAUSE Figure38-124/PAUSE Figure38-125/PAUSE"}
    if rss_mib() > MAX_RSS_MIB:
        raise MemoryError("process RSS exceeded 400 MiB")
    out = Path(args.out) if Path(args.out).is_absolute() else study / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    check_pause(args.pause)
    memory_guard("report", RUNTIME_RESERVE_MIB)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, required=True); p.add_argument("--study-root", type=Path, required=True)
    p.add_argument("--segment-report", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--pause", type=Path, nargs=3, required=True)
    args = p.parse_args(); print(json.dumps(run(args)["claims"], indent=2))


if __name__ == "__main__": main()
