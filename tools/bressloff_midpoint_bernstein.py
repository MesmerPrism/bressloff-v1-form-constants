"""Local quartile-sampled degree-four Bernstein residual diagnostics.

This module only interpolates values supplied by the caller.  It does not
evaluate a model, solve a system, or make an existence claim.
"""

import math
from fractions import Fraction

import numpy as np


QUARTILE_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
COLLOCATION_INVERSE_RATIONAL = (
    (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
    (Fraction(-13, 12), Fraction(4), Fraction(-3), Fraction(4, 3), Fraction(-1, 4)),
    (Fraction(13, 18), Fraction(-32, 9), Fraction(20, 3), Fraction(-32, 9), Fraction(13, 18)),
    (Fraction(-1, 4), Fraction(4, 3), Fraction(-3), Fraction(4), Fraction(-13, 12)),
    (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)),
)
COLLOCATION_INVERSE = np.asarray(COLLOCATION_INVERSE_RATIONAL, dtype=float)
_REMAINDER_FACTOR = (24.0 / 5.0) * (1.0 / 4.0) ** 5 / 120.0


def _json_value(value):
    array = np.asarray(value)
    if array.ndim == 0:
        return float(array)
    return array.tolist()


def _rms(value):
    array = np.asarray(value, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("RMS input must be nonempty and finite")
    scale = float(np.max(np.abs(array)))
    if scale == 0.0:
        return 0.0
    result = scale * float(np.sqrt(np.mean(np.square(array / scale))))
    if not math.isfinite(result):
        raise ValueError("RMS overflowed to a non-finite value")
    return result


def _evaluate_bernstein(controls, u):
    controls = np.asarray(controls, dtype=float)
    weights = np.asarray(
        [math.comb(4, j) * u**j * (1.0 - u) ** (4 - j) for j in range(5)],
        dtype=float,
    )
    return np.tensordot(weights, controls, axes=(0, 0))


def interpolate_residual(residual, global_f5_envelope, *, t_min=-2.0,
                         t_max=2.0, verify_eighth_points=False, compact=False):
    """Return JSON-native interval bounds for a scalar or vector residual.

    Four unit intervals are split into five quartile nodes.  Shared endpoints
    are cached, so the primary pass makes 17 callback calls.  The returned
    convex-hull bound is the largest RMS norm of the five local Bernstein
    controls, plus the fifth-derivative Lagrange remainder bound.
    """
    if not callable(residual):
        raise TypeError("residual must be callable")
    try:
        envelope = float(global_f5_envelope)
    except (TypeError, ValueError) as exc:
        raise ValueError("global_f5_envelope must be a finite nonnegative number") from exc
    if not math.isfinite(envelope) or envelope < 0.0:
        raise ValueError("global_f5_envelope must be a finite nonnegative number")
    try:
        left = float(t_min)
        right = float(t_max)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("t_min and t_max must be real finite numbers") from exc
    if not (math.isfinite(left) and math.isfinite(right)) or right <= left:
        raise ValueError("t_max must be greater than finite t_min")
    width = (right - left) / 4.0
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("span width must be finite and positive")
    try:
        remainder = _REMAINDER_FACTOR * envelope * width**5
    except OverflowError as exc:
        raise ValueError("span too large for fifth-order remainder") from exc
    if not math.isfinite(remainder):
        raise ValueError("remainder bound overflowed to a non-finite value")
    values = {}
    shape = None

    def sample(t):
        nonlocal shape
        t = float(t)
        if t not in values:
            raw = np.asarray(residual(t))
            if raw.size == 0:
                raise ValueError("residual returned an empty value")
            if np.iscomplexobj(raw):
                raise ValueError("residual must be real")
            try:
                value = np.asarray(raw, dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("residual must be a real numeric array") from exc
            if not np.all(np.isfinite(value)):
                raise ValueError("residual returned a non-finite value")
            if shape is None:
                shape = value.shape
            elif value.shape != shape:
                raise ValueError("residual returned mismatched shapes")
            values[t] = value.copy()
        return values[t]

    intervals = []
    # Compute each shared abscissa once, including non-dyadic endpoints.
    grid = [left + i * (width / 8.0) for i in range(32)] + [right]
    if any(x >= y for x, y in zip(grid, grid[1:])) or width**5 == 0:
        raise ValueError("span too small for distinct samples or remainder")
    boundaries = grid[::8]
    for interval_index in range(4):
        a = boundaries[interval_index]
        b = boundaries[interval_index + 1]
        points = grid[8 * interval_index:8 * interval_index + 9:2]
        samples = np.stack([sample(point) for point in points], axis=0)
        try:
            with np.errstate(over="raise", invalid="raise"):
                controls = np.tensordot(COLLOCATION_INVERSE, samples, axes=(1, 0))
        except FloatingPointError as exc:
            raise ValueError("Bernstein controls overflowed or became non-finite") from exc
        control_rms = [_rms(control) for control in controls]
        item = {
            "index": interval_index,
            "domain": [float(a), float(b)],
            "sample_rms": [_rms(value) for value in samples],
            "control_rms": control_rms,
            "max_control_rms": float(max(control_rms)),
            "remainder": float(remainder),
            "bound": float(max(control_rms) + remainder),
        }
        if not compact:
            item["samples"] = [_json_value(value) for value in samples]
            item["controls"] = [_json_value(value) for value in controls]
        if verify_eighth_points:
            eighth = []
            for fraction in (0.125, 0.375, 0.625, 0.875):
                t = grid[8 * interval_index + int(8 * fraction)]
                actual = sample(t)
                estimated = _evaluate_bernstein(controls, fraction)
                probe = {"t": float(t), "error_rms": _rms(actual - estimated)}
                if compact:
                    probe["value_rms"] = _rms(actual)
                    probe["interpolant_rms"] = _rms(estimated)
                else:
                    probe["value"] = _json_value(actual)
                    probe["interpolant"] = _json_value(estimated)
                eighth.append(probe)
            item["eighth_point_verification"] = {
                "points": eighth,
                "max_observed_rms_error": float(max(point["error_rms"] for point in eighth)),
                "remainder_check": "observational only; not a proof",
            }
        intervals.append(item)

    max_control = max(item["max_control_rms"] for item in intervals)
    return {
        "degree": 4,
        "node_fractions": list(QUARTILE_FRACTIONS),
        "interval_count": 4,
        "callback_calls": len(values),
        "global_envelope": envelope,
        "global_fifth_derivative_rms_envelope": envelope,
        "unit_remainder_factor": _REMAINDER_FACTOR,
        "remainder_factor": float(_REMAINDER_FACTOR * width**5),
        "max_control_rms": float(max_control),
        "max_bound": float(max_control + remainder),
        "intervals": intervals,
        "finite_precision_note": (
            "Bounds inherit callback and floating-point errors; controls are "
            "computed from float representations of the exact rational inverse."
        ),
        "claim_level": "diagnostic interpolation bound; no existence conclusion",
    }
