"""Blockwise quartic interval envelopes for the lifted response slope.

This is a finite floating-point diagnostic.  Bernstein coefficient ranges are
the exact-arithmetic enclosure being approximated; the final small padding is
explicitly nonrigorous and is included to avoid claiming machine arithmetic is
outward rounded.
"""
import math
from pathlib import Path

import numpy as np

from bressloff_midpoint_tube import lift_block


def _check(pause, guard, label):
    if guard is not None:
        guard(label)
    for marker in pause or ():
        if Path(marker).exists():
            raise RuntimeError(f"pause marker present: {marker}")


def _bernstein_coefficients(coefficients, left, right):
    """Convert low-first power coefficients on [left,right] to Bernstein."""
    coefficients = np.asarray(coefficients)
    degree = coefficients.shape[0] - 1
    width = right - left
    power = [np.zeros_like(coefficients[0], dtype=float) for _ in range(degree + 1)]
    for i, value in enumerate(coefficients):
        for j in range(i + 1):
            power[j] += math.comb(i, j) * left ** (i - j) * width ** j * value
    return np.asarray([
        sum(power[j] * math.comb(k, j) / math.comb(degree, j)
            for j in range(k + 1))
        for k in range(degree + 1)
    ])


def _slope(x, bias):
    y = np.tanh(x)
    return (1.0 - y * y) / (1.0 - bias * y) ** 2


def _slope_range(xmin, xmax, bias):
    """Return the slope range on a field interval, including its interior peak."""
    if not (np.isfinite(xmin).all() and np.isfinite(xmax).all()):
        raise ValueError("non-finite Bernstein field envelope")
    if np.any(xmin > xmax):
        raise ArithmeticError("reversed field envelope")
    lo = _slope(xmin, bias)
    hi = _slope(xmax, bias)
    stationary = math.atanh(bias)
    peak = _slope(np.full_like(xmin, stationary), bias)
    inside = (xmin <= stationary) & (stationary <= xmax)
    return np.minimum(lo, hi), np.where(inside, np.maximum(np.maximum(lo, hi), peak), np.maximum(lo, hi))


def _inversion(field):
    index = (-np.arange(field.shape[0])) % field.shape[0]
    return field[np.ix_(index, index)]


def bound_response_slopes(a, coeffs, left, right, pause=(), guard=None, block_size=3,
                         allowance=64.0):
    """Bound pointwise response slopes for a quartic field path on [left,right].

    Parameters use the generated ``bressloff_oversample.Padded`` convention:
    ``coeffs[k]`` is the physical-grid coefficient of ascending power ``t**k``.
    The returned ``smin`` is the global lower envelope and ``upper`` is the
    conservative, inversion-symmetrized lifted upper envelope.
    """
    if np.iscomplexobj(coeffs):
        raise ValueError("coefficients must be real")
    if not np.isfinite(allowance) or allowance < 0:
        raise ValueError("roundoff allowance must be finite and nonnegative")
    coeffs = np.asarray(coeffs, dtype=float)
    if coeffs.ndim != 4 or coeffs.shape[0] != 5:
        raise ValueError("coeffs must have shape (5,N,N,M)")
    if coeffs.shape[1] != coeffs.shape[2] or coeffs.shape[1] != a.h.n:
        raise ValueError("coefficients do not match Padded retained grid")
    if a.p != 3 * a.h.n or not (0 < coeffs.shape[3] <= a.h.m):
        raise ValueError("expected a 3N Padded grid and a nonempty orientation subset")
    if not (np.isfinite(left) and np.isfinite(right) and left < right):
        raise ValueError("expected finite left < right")
    if not np.isfinite(coeffs).all():
        raise ValueError("coeffs contain non-finite values")
    even_scale = max(1.0, float(np.max(np.abs(coeffs))))
    even_defect = max(float(np.max(np.abs(v - _inversion(v)))) for v in coeffs)
    if even_defect > 256.0 * np.finfo(float).eps * even_scale:
        raise ValueError("coeffs must be spatial-inversion even")
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be positive")
    bias = float(a.h.bias)
    if not np.isfinite(bias) or abs(bias) >= 1.0:
        raise ValueError("bias must be finite and strictly inside (-1,1)")

    upper = np.empty((a.p, a.p, coeffs.shape[3]), dtype=float)
    lower = np.empty_like(upper)
    block_count = 0
    for start in range(0, coeffs.shape[3], block_size):
        _check(pause, guard, f"interval block {start}")
        stop = min(start + block_size, coeffs.shape[3])
        lifted = np.asarray([lift_block(a.h, v, start, stop) for v in coeffs])
        bernstein = _bernstein_coefficients(lifted, float(left), float(right))
        xmin = np.min(bernstein, axis=0)
        xmax = np.max(bernstein, axis=0)
        lo, hi = _slope_range(xmin, xmax, bias)
        # Preserve the exact inversion permutation conservatively, including
        # roundoff introduced by FFT lifting.
        lower[:, :, start:stop] = np.minimum(lo, _inversion(lo))
        upper[:, :, start:stop] = np.maximum(hi, _inversion(hi))
        block_count += 1

    scale = max(1.0, float(np.max(np.abs(upper))), float(np.max(np.abs(lower))))
    pad = allowance * np.finfo(float).eps * scale
    lower -= pad
    upper += pad
    analytic_cap = 1.0 / (1.0 - bias * bias)
    # The upper envelope must stay below d for dI - S_upper to be PSD.
    upper = np.minimum(upper, analytic_cap)
    if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("non-finite slope envelope")
    smin = float(np.min(lower))
    if smin <= 0.0:
        raise ArithmeticError("response slope lower envelope is not positive")
    diagnostics = {
        "format": "bressloff-midpoint-interval-v1",
        "interval": [float(left), float(right)],
        "degree": 4,
        "lifted_grid": [int(a.p), int(a.p), int(coeffs.shape[3])],
        "blocks": block_count,
        "block_size": int(block_size),
        "bias": bias,
        "even_defect": even_defect,
        "analytic_slope_cap": float(analytic_cap),
        "nonrigorous_outward_allowance": float(pad),
        "lower_min": smin,
        "upper_max": float(np.max(upper)),
    }
    return smin, upper, diagnostics
