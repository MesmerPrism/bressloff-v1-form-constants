"""Independent bounded-memory physical-space eigenmode verification.

The public entry point deliberately has no solver dependency.  It converts a
real centered coefficient vector to physical space, evaluates the retained
band with one orientation and one 3N lift at a time, and applies the WIDER
diagonal in small coordinate tiles.  All norms are accumulated by Parseval.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2, ifft2, ifftshift
from types import SimpleNamespace

import bressloff_angular_defect as defect
import bressloff_angular_rate as angular
from bressloff_exchange import response
import bressloff_wider as wider


M96 = 96
Q = float(angular.Q)
MU = float(angular.MU)
BIAS = float(angular.BIAS)
SHIFT = tuple(float(x) for x in angular.SHIFT)
DEFAULT_ORDER = 4698
DIAGONAL_BATCH = 8
MAX_SELECTED = 250_000
FLOAT_BYTES = np.dtype(np.float64).itemsize
COMPLEX_BYTES = np.dtype(np.complex128).itemsize


def _check_guard(guard):
    if guard is not None:
        if not callable(guard):
            raise TypeError("guard must be callable or None")
        guard()


def _finite_real_array(value, shape, label):
    if not isinstance(value, np.ndarray) or value.shape != shape:
        raise ValueError(f"{label} must have shape {shape}")
    if value.dtype != np.float64 or not np.isfinite(value).all():
        raise ValueError(f"{label} must be finite float64")


def _resolve_order(order):
    if order is None:
        return DEFAULT_ORDER
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise ValueError("order must be a positive integer")
    if int(order) < 1:
        raise ValueError("order must be a positive integer")
    return int(order)


def _physical_norm_sq(coeff, n, *, positive=True):
    """Parseval for scipy's norm='forward' two-dimensional transforms."""
    value = float(n * n * np.vdot(coeff, coeff).real)
    if not np.isfinite(value) or value < 0.0 or (positive and value <= 0.0):
        raise FloatingPointError("non-finite or zero Parseval norm")
    return value


def _band(field, physical, guard):
    """Return the retained FFT-order slope band, streaming orientations."""
    n = field.shape[0]
    p = 3 * n
    result = np.empty((n, n, M96), dtype=np.complex128)
    for k in range(M96):
        _check_guard(guard)
        base = defect.spatial_lift(field[..., k], p)
        lifted = defect.spatial_lift(physical[..., k], p)
        slope = response(base, BIAS)[1]
        if not np.isfinite(slope).all() or np.any(slope <= 0.0):
            raise FloatingPointError("response slope is non-positive or non-finite")
        result[..., k] = defect.retained_fft(slope * lifted, n)
        if not np.isfinite(result[..., k]).all():
            raise FloatingPointError("retained slope band is non-finite")
        del base, lifted, slope
    return result


def _quadrature(order):
    """Build the WIDER quadrature tables once for the complete diagonal."""
    nodes, weights = wider.c.roots_legendre(order)
    angles = nodes * np.pi / 3.0
    phi = np.pi * (np.arange(M96)[:, None] / M96 + nodes[None, :] / 3.0)
    return (nodes, weights, np.cos(phi), np.sin(phi),
            np.concatenate((angles - np.pi, angles, angles + np.pi)))


def _diagonal_point_batch(ix, iy, shift, order, quadrature):
    """Exact wider.symbol formula for at most four retained coordinate pairs."""
    nodes, weights, co, si, periodic = quadrature
    h = SimpleNamespace(m=M96, c={"angle": 120, "critical_q": Q,
                                   "scale": 1.0, "cells": 1})
    x, y = wider.s.wave(h.c, ix + shift[0], iy + shift[1])
    x, y = np.asarray(x).reshape(-1), np.asarray(y).reshape(-1)
    radius = np.hypot(x, y)
    half = np.arcsin(10.0 / np.maximum(radius, 10.0))[:, None]
    center = (np.arctan2(y, x)[:, None] - np.pi * np.arange(M96)[None, :] / M96) % np.pi - np.pi / 2.0
    left = np.searchsorted(periodic, center - half - 1.0e-12)
    right = np.searchsorted(periodic, center + half + 1.0e-12)
    all_nodes = radius <= 10.0
    left[all_nodes], right[all_nodes] = order, 2 * order
    count = (right - left).ravel()
    result = np.zeros((len(x), M96), dtype=np.float64)
    if np.all(all_nodes):
        for node_start in range(0, order, 256):
            node_stop = min(order, node_start + 256)
            d = 0.5 * (x[:, None, None] * co[None, :, node_start:node_stop]
                       + y[:, None, None] * si[None, :, node_start:node_stop]) ** 2
            result += 0.1 * np.sum(weights[node_start:node_stop][None, None, :]
                                   * (np.exp(-d) - np.exp(-9.0 * d)), axis=2)
        return result
    end = np.cumsum(count)
    if len(end) == 0 or end[-1] == 0:
        return result
    if end[-1] > MAX_SELECTED and len(x) > 1:
        pieces = [_diagonal_point_batch(ix[i:i + 1], iy[i:i + 1], shift,
                                        order, quadrature) for i in range(len(x))]
        return np.concatenate(pieces, axis=0)
    if end[-1] > MAX_SELECTED:
        for channel in range(M96):
            nodes_for_channel = np.arange(left[0, channel], right[0, channel]) % order
            d = 0.5 * (x[0] * co[channel, nodes_for_channel]
                       + y[0] * si[channel, nodes_for_channel]) ** 2
            result[0, channel] = 0.1 * np.dot(
                weights[nodes_for_channel], np.exp(-d) - np.exp(-9.0 * d))
        return result
    offsets = end - count
    selected = np.repeat(np.arange(len(count)), count)
    node = (np.arange(len(selected)) + (left.ravel() - offsets)[selected]) % order
    channel = selected % M96
    point = selected // M96
    d = 0.5 * (x[point] * co[channel, node] + y[point] * si[channel, node]) ** 2
    terms = weights[node] * (np.exp(-d) - np.exp(-9.0 * d))
    result.reshape(-1)[count > 0] = 0.1 * np.add.reduceat(terms, offsets[count > 0])
    return result


def _build_diagonal(n, order, guard):
    """Build the signed FFT-order diagonal once, using four-point batches."""
    indices = np.rint(np.fft.fftfreq(n) * n).astype(int)
    diagonal = np.empty((n, n, M96), dtype=np.float64)
    quadrature = _quadrature(order)
    flat_x, flat_y = np.meshgrid(indices, indices, indexing="ij")
    flat_x, flat_y = flat_x.ravel(), flat_y.ravel()
    for start in range(0, len(flat_x), 4):
        _check_guard(guard)
        stop = min(len(flat_x), start + 4)
        diagonal.reshape(-1, M96)[start:stop] = _diagonal_point_batch(
            flat_x[start:stop], flat_y[start:stop], SHIFT, order, quadrature)
    if not np.isfinite(diagonal).all():
        raise FloatingPointError("WIDER diagonal is non-finite")
    return diagonal


def _action_from_band(band, vector_coeff, diagonal, guard):
    """Combine diagonal and local mixing in one tiled pass over the band."""
    n = band.shape[0]
    local = defect.physical_local(M96)
    image = -vector_coeff.astype(np.complex128, copy=True)
    for start in range(0, n, DIAGONAL_BATCH):
        _check_guard(guard)
        stop = min(n, start + DIAGONAL_BATCH)
        tile = band[:, start:stop, :]
        image[:, start:stop, :] += MU * (tile * diagonal[:, start:stop, :] + tile @ local)
        if not np.isfinite(image[:, start:stop, :]).all():
            raise FloatingPointError("physical-space action is non-finite")
    return image


def verify_vector(field, vector, rate, order=None, guard=None):
    """Verify a real centered M96 vector using independent physical operations.

    ``guard`` is called before every orientation and diagonal tile, allowing a
    caller to implement wall-clock, PAUSE-sentinel, or memory-pressure stops.
    The returned keys intentionally match ``bressloff_angular_krylov``.
    """
    _check_guard(guard)
    if not isinstance(field, np.ndarray) or field.ndim != 3:
        raise ValueError("field must be an ndarray")
    n = field.shape[0]
    if field.shape != (n, n, M96):
        raise ValueError("field must have shape (N,N,96)")
    _finite_real_array(field, field.shape, "field")
    _finite_real_array(vector, field.shape, "vector")
    if not np.any(vector):
        raise ValueError("vector must be nonzero")
    if not np.isscalar(rate) or not np.isfinite(rate):
        raise ValueError("rate must be finite")
    selected_order = _resolve_order(order)

    physical = ifft2(ifftshift(vector, axes=(0, 1)), axes=(0, 1), norm="forward")
    if not np.isfinite(physical).all():
        raise FloatingPointError("physical vector is non-finite")
    # The input is already a centered real coefficient array.  Its FFT-order
    # representation is the exact inverse shift used to form ``physical``.
    vector_coeff = ifftshift(vector, axes=(0, 1))
    vector_norm_sq = _physical_norm_sq(vector_coeff, n)
    band = _band(field, physical, guard)
    denominator = n * n * np.vdot(band, vector_coeff).real
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise FloatingPointError("metric denominator is non-positive or non-finite")
    del physical
    diagonal = _build_diagonal(n, selected_order, guard)
    action = _action_from_band(band, vector_coeff, diagonal, guard)
    quotient = (n * n * np.vdot(band, action) / denominator)
    remainder = action.copy()
    for start in range(0, n, DIAGONAL_BATCH):
        _check_guard(guard)
        stop = min(n, start + DIAGONAL_BATCH)
        remainder[start:stop] -= float(rate) * vector_coeff[start:stop]
    physical_residual = np.sqrt(_physical_norm_sq(remainder, n, positive=False) / vector_norm_sq)
    del band, action, diagonal, vector_coeff

    remainder_physical = ifft2(remainder, axes=(0, 1), norm="forward")
    remainder_band = _band(field, remainder_physical, guard)
    metric_square = (n * n * np.vdot(remainder_band, remainder).real / denominator)
    if not np.isfinite(metric_square) or metric_square < -1e-12:
        raise FloatingPointError("metric residual is non-finite or negative")
    metric_residual = np.sqrt(max(0.0, metric_square))
    values = (float(physical_residual), float(metric_residual),
              [float(quotient.real), float(quotient.imag)])
    if not all(np.isfinite(x) for x in (values[0], values[1], *values[2])):
        raise FloatingPointError("verification result is non-finite")
    return {"physical_residual": values[0], "metric_residual": values[1],
            "metric_quotient": values[2]}


def memory_budget(n=495, batch=DIAGONAL_BATCH):
    """Conservative extra-byte bound, excluding caller field and vector.

    The bound includes the retained N-by-N-by-96 complex band/action and the
    largest 3N-by-3N complex orientation lift plus one diagonal tile.  It is
    intentionally reported so callers can reject a run before allocation.
    """
    base = n * n * M96 * (COMPLEX_BYTES * 3 + FLOAT_BYTES * 2)
    lift = (3 * n) * (3 * n) * COMPLEX_BYTES * 4
    tile = (n * batch * M96 * (COMPLEX_BYTES + FLOAT_BYTES)
            + 32 * MAX_SELECTED)
    return {"bound_bytes": int(base + lift + tile),
            "bound_mib": float((base + lift + tile) / 2**20),
            "components": {"band_action_coefficients": int(base),
                            "orientation_lift_and_product": int(lift),
                            "diagonal_tile": int(tile)},
            "excludes": ["caller field", "caller vector", "Python/FFT allocator overhead"],
            "batch_coordinates": int(batch)}
