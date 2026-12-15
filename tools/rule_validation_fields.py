"""FFT-based periodic fields for the Rule 1D, 2D and coupled-domain diagnostics."""
import base64

import numpy as np
from scipy.special import expit
from scipy.fft import rfftn, irfftn

from rule_crosscheck import WEIGHTS, TAU


def integrate_fields(periods, amplitudes, seeds, n, dim, steps, cycles, coupling=None, save=4):
    """Fixed phase step explicit midpoint integration. Return the final save cycles."""
    count = len(periods)
    domain = (n,) * dim
    axes = tuple(range(-dim, 0))
    shape = (count,) + (1,) * dim
    dt = np.asarray(periods).reshape(shape) / steps
    drive = np.asarray(amplitudes).reshape(shape) ** 2
    state = np.array([np.random.default_rng(s).uniform(.16, .24, (2,) + domain)
                      for s in seeds]).swapaxes(0, 1).copy()
    # Full periodic discrete Gaussian, independently normalized on each axis.
    x = np.minimum(np.arange(n), n - np.arange(n))
    distance2 = sum(v**2 for v in np.meshgrid(*([x]*dim), indexing="ij", sparse=True))
    kernels = np.array([np.exp(-distance2 / sigma**2) for sigma in (2., 5.)])
    kernels /= kernels.sum(axis=axes, keepdims=True)
    filters = rfftn(kernels, axes=axes)[:, None]
    stimulus = expit(50. * (np.sin(np.pi * np.arange(2*steps) / steps) - .8))

    def rhs(y, phase):
        e, i = irfftn(rfftn(y, axes=axes) * filters, s=domain, axes=axes)
        if coupling is not None:
            e = (1.-coupling) * e + coupling * e[np.arange(count) ^ 1]
        de = expit(WEIGHTS[0, 0]*e + WEIGHTS[0, 1]*i - 2. + drive*stimulus[phase]) - y[0]
        di = expit(WEIGHTS[1, 0]*e + WEIGHTS[1, 1]*i - 3.5) - y[1]
        return np.array([de/TAU[0], di/TAU[1]])

    if not 3 <= save <= cycles:
        raise ValueError("Need at least three stored periods")
    fields = np.empty((count, save * steps) + domain, dtype=np.float32)
    for k in range(cycles * steps):
        phase = 2 * (k % steps)
        mid = state + (.5*dt) * rhs(state, phase)
        state += dt * rhs(mid, phase+1)
        if k >= (cycles-save)*steps:
            fields[:, k-(cycles-save)*steps] = state[0]
    if not np.all(np.isfinite(fields)):
        raise ArithmeticError("Nonfinite spatial simulation")
    return fields


def correlation(x, y):
    denom = np.sqrt(np.mean(x*x) * np.mean(y*y))
    if denom < 1e-14:
        return None
    return float(np.clip(np.mean(x*y)/denom, -1., 1.))


def analyze(y, steps):
    """Temporal correlations remove the instantaneous spatial mean."""
    sites = y.astype(float).reshape(len(y), -1)
    contrast = float(np.mean(abs(sites - sites[:, :1])))
    centered = sites - sites.mean(axis=1, keepdims=True)
    lag_t = correlation(centered[steps:], centered[:-steps])
    lag_2t = correlation(centered[2*steps:], centered[:-2*steps])
    result = dict(contrast=contrast, corr_t=lag_t, corr_2t=lag_2t)
    if y.ndim == 2:
        power = np.mean(abs(np.fft.rfft(centered))**2, axis=0)
        result["dominant_cycles"] = int(np.argmax(power[1:])+1) if lag_t is not None else None
    return result


def spatial_checks():
    periods = [42, 45, 50, 55, 108, 118]
    steps = 256
    fields = integrate_fields(periods, [.8]*6, [1]*6, 100, 1, steps, 40, save=12)
    early = []
    for period, series in zip(periods, fields):
        duration = 500 if period < 100 else 1000
        # Sample the entire source-length window at 1 ms, linearly interpolating
        # centered integrator phases. Fixed 0–1 scale avoids per-panel rescaling.
        pos = len(series)-1 - np.arange(duration-1, -1, -1)*steps/period
        lo = np.floor(pos).astype(int)
        hi = np.ceil(pos).astype(int)
        frame = series[lo] + (pos-lo)[:, None]*(series[hi]-series[lo])
        pixels = np.rint(np.clip(frame, 0., 1.)*255.).astype(np.uint8)
        early.append(dict(period_ms=period, amplitude=.8, effective_drive=.64,
                          width=100, height=duration, sample_interval_ms=1,
                          encoding="base64", channels=1, color_space="normalized-luma",
                          data_base64=base64.b64encode(pixels).decode(),
                          **analyze(series[-8*steps:], steps)))

    def grid(periods, amplitudes, n, dim, steps, cycles):
        cases = [(p, a) for p in periods for a in amplitudes]
        rows = []
        # Limit the retained 2D histories to one case at a time.
        for start in range(0, len(cases), 1 if dim == 2 else len(cases)):
            batch = cases[start:start+(1 if dim == 2 else len(cases))]
            fields = integrate_fields(*zip(*batch), [1]*len(batch), n, dim, steps, cycles)
            for (p, a), series in zip(batch, fields):
                rows.append(dict(period_ms=p, amplitude=a, effective_drive=a*a,
                                 **analyze(series, steps)))
        return dict(n=n, dimension=dim, steps_per_period=steps, cycles=cycles,
                    averaging_periods=4, rows=rows)

    one = grid([35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145],
               [.4, .6, .8, 1., 1.2], 100, 1, 256, 32)
    two = grid([55, 85, 120], [.4, .8], 64, 2, 128, 16)
    return dict(figure2=early, figure3=one, figure6=two)


def coupled_checks():
    rows = []
    for period in (55, 120):
        for c in (0., .02):
            fields = integrate_fields([period]*4, [.8]*4, [1, 2, 3, 4], 64, 2, 128, 16,
                                      coupling=c)
            for j in (0, 2):
                left, right = fields[j:j+2].astype(float)
                left -= left.mean(axis=(1, 2), keepdims=True)
                right -= right.mean(axis=(1, 2), keepdims=True)
                # Same-site correlation is sensitive to spatial phase shifts.
                rows.append(dict(period_ms=period, coupling=c, seeds=[j+1, j+2],
                                 same_site_correlation=correlation(left, right),
                                 left_std=float(np.sqrt(np.mean(left*left))),
                                 right_std=float(np.sqrt(np.mean(right*right)))))
    return dict(n=64, amplitude=.8, effective_drive=.64, steps_per_period=128,
                cycles=16, averaging_periods=4, rows=rows)
