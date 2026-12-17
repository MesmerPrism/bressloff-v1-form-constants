"""Bounded-memory real Toeplitz operator for the Figure 38 N495 kernel."""

import os
from types import SimpleNamespace

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.fft import fft2, rfft2, irfft2, next_fast_len

import bressloff_sectors as sectors
import bressloff_wider as wider
from bressloff_angular_rate import BIAS, MU, Q, SHIFT, ORDERS, response, spatial_lift
from bressloff_continuum import schedule


N, M = 495, 96
N495_ORDER = int(schedule(Q, N)["nodes"])
DEFAULT_REFERENCE_ORDER = 2273
IMAG_TOL = 1e-12


class StreamedKrylov:
    """Real retained-band ``S`` and ``mu*K`` operators.

    The real half-spectrum symbol is retained for all orientations; construction
    and application materialize at most four orientations of FFT scratch.  The
    input field is used only while constructing the symbol and is not retained.
    ``guard`` is called between orientation and spatial chunks and before every
    matvec.  It may raise to stop a bounded run.
    """

    def __init__(self, field, order=None, guard=None):
        self._guard = guard or (lambda: None)
        self._guard()
        if (field.ndim != 3 or field.shape[2] != M or field.shape[0] != field.shape[1]
                or field.dtype != np.float64 or not np.isfinite(field).all()):
            raise ValueError("expected finite float64 (N,N,96) field")
        n = field.shape[0]
        order = _resolve_order(n, order)
        self._n = n
        self._p = 3 * n
        inversion = sectors.b.even(field)
        defect = float(np.max(np.abs(field - inversion)))
        if defect > IMAG_TOL:
            raise ArithmeticError(f"inversion defect {defect:.3e}")
        self._ix = sectors.indices(n, SHIFT[0])
        self._iy = sectors.indices(n, SHIFT[1])
        self.shape = (len(self._ix), len(self._iy), M)
        self.size = (next_fast_len(2 * self.shape[0] - 1, real=True),
                     next_fast_len(2 * self.shape[1] - 1, real=True))
        self._symbol = np.empty((M, self.size[0], self.size[1] // 2 + 1), dtype=np.float64)
        self._build_symbol(field)
        self.diagonal = np.empty(self.shape, dtype=np.float64)
        self._build_diagonal(order)
        self.local = rate_local(M)
        self.mu = MU
        self.slope_fft_imag_defect = self._slope_imag
        self.inversion_defect = defect
        self._guard()

    def _build_symbol(self, field):
        l0, l1, _ = self.shape
        x = np.arange(1 - l0, l0)
        y = np.arange(1 - l1, l1)
        max_imag = 0.0
        for k in range(M):
            self._guard()
            lifted = spatial_lift(field[..., k], self._p)
            slope = response(lifted, BIAS)[1]
            if not np.all(slope > 0):
                raise ArithmeticError("non-positive response slope")
            coeff = fft2(slope, norm="forward")
            max_imag = max(max_imag, float(np.max(np.abs(coeff.imag))))
            if max_imag > IMAG_TOL:
                raise ArithmeticError(f"slope FFT imaginary defect {max_imag:.3e}")
            toeplitz = np.zeros((self.size[0], self.size[1]), dtype=np.float64)
            toeplitz[np.ix_(x, y)] = coeff[np.ix_(x, y)].real
            spectrum = rfft2(toeplitz)
            spectrum_imag = float(np.max(np.abs(spectrum.imag)))
            max_imag = max(max_imag, spectrum_imag)
            if spectrum_imag > IMAG_TOL:
                raise ArithmeticError(f"real symbol imaginary defect {spectrum_imag:.3e}")
            self._symbol[k] = spectrum.real
        self._slope_imag = max_imag

    def _build_diagonal(self, order):
        h = SimpleNamespace(m=M, c=dict(angle=120, critical_q=Q, scale=1., cells=1))
        nodes, weights = wider.c.roots_legendre(order)
        angles = nodes * np.pi / 3
        phi = np.pi * (np.arange(M)[:, None] / M + nodes / 3)
        co, si = np.cos(phi), np.sin(phi)
        periodic = np.concatenate((angles - np.pi, angles, angles + np.pi))
        rows = self.shape[0]
        center = rows // 2
        for row in range(rows):
            col = 0
            while col < self.shape[1]:
                chunk = _column_chunk(self._ix[row], self._iy[col], center)
                stop = min(self.shape[1], col + chunk)
                self._guard()
                self.diagonal[row:row + 1, col:stop] = _wider_chunk(
                    h, self._ix[row:row + 1], self._iy[col:stop], SHIFT,
                    order, nodes, weights, co, si, periodic)
                col = stop

    def multiply(self, value, out=None):
        value = _check_value(value, self.shape)
        out = _prepare_out(out, self.shape)
        _check_alias(value, out)
        for start in range(0, M, 4):
            self._guard()
            stop = min(M, start + 4)
            z = rfft2(value[..., start:stop].transpose(2, 0, 1), s=self.size)
            z *= self._symbol[start:stop]
            image = irfft2(z, s=self.size, overwrite_x=True)
            del z
            out[..., start:stop] = image[:, :self.shape[0], :self.shape[1]].transpose(1, 2, 0)
            del image
        return out

    def kernel(self, value, out=None):
        value = _check_value(value, self.shape)
        out = _prepare_out(out, self.shape)
        _check_alias(value, out)
        for start in range(0, self.shape[0], 8):
            self._guard()
            stop = min(self.shape[0], start + 8)
            out[start:stop] = self.mu * (
                value[start:stop] @ self.local +
                value[start:stop] * self.diagonal[start:stop])
        return out


def rate_local(m):
    from bressloff_angular_rate import physical_local
    return physical_local(m)


def _column_chunk(row_index, col_index, center):
    radius = abs(float(row_index)) + abs(float(col_index))
    if radius <= 16:
        return 4
    if radius <= 96:
        return 10
    return 64


def _resolve_order(n, order):
    if order is not None:
        return order
    return N495_ORDER if n == N else DEFAULT_REFERENCE_ORDER


def _wider_chunk(h, ix, iy, shift, order, nodes, weights, co, si, periodic):
    x, y = wider.s.wave(h.c, ix[:, None] + shift[0], iy[None, :] + shift[1])
    x, y = np.broadcast_arrays(x, y)
    result = _wider_points(h, x.ravel(), y.ravel(), order, nodes, weights, co, si, periodic)
    return result.reshape(len(ix), len(iy), h.m)


def _wider_points(h, x, y, order, nodes, weights, co, si, periodic):
    result = np.zeros((x.size, h.m), dtype=np.float64)
    for start in range(0, len(x), 96):
        a, b = x[start:start + 96], y[start:start + 96]
        radius = np.hypot(a, b)
        half = np.arcsin(10 / np.maximum(radius, 10))[:, None]
        delta = np.arctan2(b, a)[:, None] - np.pi * np.arange(h.m) / h.m
        center_angle = delta % np.pi - np.pi / 2
        left = np.searchsorted(periodic, center_angle - half - 1.e-12)
        right = np.searchsorted(periodic, center_angle + half + 1.e-12)
        all_nodes = radius <= 10
        left[all_nodes], right[all_nodes] = order, 2 * order
        count = (right - left).ravel()
        end = np.cumsum(count)
        if not len(end) or end[-1] == 0:
            continue
        if end[-1] > 4 * h.m * order and len(a) > 1:
            split = len(a) // 2
            result[start:start + split] = _wider_points(
                h, a[:split], b[:split], order, nodes, weights, co, si, periodic)
            result[start + split:start + len(a)] = _wider_points(
                h, a[split:], b[split:], order, nodes, weights, co, si, periodic)
            continue
        offsets = end - count
        selected = np.repeat(np.arange(len(count)), count)
        node = (np.arange(len(selected)) +
                (left.ravel() - offsets)[selected]) % order
        channel = selected % h.m
        point = selected // h.m
        d = .5 * (a[point] * co[channel, node] + b[point] * si[channel, node]) ** 2
        terms = weights[node] * (np.exp(-d) - np.exp(-9 * d))
        target = result[start:start + len(a)].reshape(-1)
        target[count > 0] = .1 * np.add.reduceat(terms, offsets[count > 0])
    return result


def _check_value(value, shape):
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != np.float64:
        raise ValueError(f"expected float64 value with shape {shape}")
    return value


def _prepare_out(out, shape):
    if out is None:
        return np.empty(shape, dtype=np.float64, order="C")
    if (not isinstance(out, np.ndarray) or out.shape != shape or out.dtype != np.float64
            or not out.flags.c_contiguous):
        raise ValueError("out must be C-contiguous float64 with the operator shape")
    return out


def _check_alias(value, out):
    if np.shares_memory(value, out):
        identical = (value.__array_interface__["data"][0] == out.__array_interface__["data"][0]
                     and value.strides == out.strides and value.shape == out.shape)
        if not identical:
            raise ValueError("input and output may only be identical overlapping views")


def memory_estimate(n=495, m=96, batch=4):
    """Conservative peak NumPy data-byte estimate, excluding caller vectors/interpreter."""
    order = N495_ORDER if n == N else DEFAULT_REFERENCE_ORDER
    l = len(sectors.indices(n, SHIFT[0]))
    r = len(sectors.indices(n, SHIFT[1]))
    s0 = next_fast_len(2 * l - 1, real=True)
    s1 = next_fast_len(2 * r - 1, real=True)
    symbol = m * s0 * (s1 // 2 + 1) * 8
    diagonal = l * r * m * 8
    # Construction retains the symbol while one orientation's lifted field,
    # slope, complex Fourier coefficients, Toeplitz buffer, and rfft output are live.
    lifted = 2 * (3 * n) ** 2 * 8
    coeff = (3 * n) ** 2 * 16
    toeplitz = s0 * s1 * 8
    build_spectrum = s0 * (s1 // 2 + 1) * 16
    build_indices = (2 * l + 2 * r) * 8
    build_peak = symbol + lifted + coeff + toeplitz + build_spectrum + build_indices

    # The diagonal phase retains symbol and diagonal, then one bounded tile's
    # masks, indices, and selected quadrature terms. Recursive splitting bounds
    # selected indices for center, middle, and far tiles alike.
    shared = (6 * order + 3 * m * order) * 8
    tile_peak = shared + _tile_scratch_bytes(m, order, 64)
    diagonal_peak = symbol + diagonal + tile_peak

    # Matvec scratch is a separate phase from construction and diagonal build.
    fft_complex = batch * s0 * (s1 // 2 + 1) * 16
    fft_real = batch * s0 * s1 * 8
    band = batch * l * r * 8
    local_block = batch * l * r * 8
    matvec_peak = symbol + diagonal + fft_complex + fft_real + band + local_block
    return max(build_peak, diagonal_peak, matvec_peak)


def _tile_scratch_bytes(m, order, points):
    selected_cap = 4 * m * order
    point_channels = points * m
    # Point geometry, three point-channel masks, four point-channel index arrays,
    # ten selected-index/temporary arrays, and fixed tile bookkeeping.
    fixed = 3 * points + 7 * point_channels
    selected = 10 * selected_cap
    return (fixed + selected) * 8
