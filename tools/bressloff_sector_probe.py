"""Check a Bloch eigenpair using real nonlinear perturbations of one cell.

Phase projection recovers the complex envelope without repeating the spatial
grid. Independent centered differences at two amplitudes cancel the leading
quadratic step error. Only retained coefficients enter the reported norms.
Stationarity of the supplied base field is a separate check by the caller.
"""
import numpy as np
from scipy.fft import fft2, ifft2
from scipy.signal import resample
from scipy.special import roots_legendre


CHUNK = 4
PHASES = np.pi*np.arange(3)/3
STEP = 2.e-4


def _envelope(v, mask, carrier):
    z = np.zeros((*carrier.shape, v.shape[-1]), dtype=complex)
    z[mask] = v
    z = ifft2(z, axes=(0, 1), norm="forward", overwrite_x=True)
    z *= carrier[:, :, None]
    return z


def _response(u, bias):
    y = np.tanh(u)
    return y/(1-bias*y)


def _difference(u, direction, bias, step):
    delta = step*direction
    return (_response(u+delta, bias)-_response(u-delta, bias))/(2*step)


def _sample(base, z, bias, step):
    # 2 mean(exp(-i alpha) Re(exp(i alpha) z)) = z, even when the
    # conjugate sector coincides with the original at a half step.
    result = np.zeros_like(z)
    for angle in PHASES:
        phase = np.exp(1j*angle)
        direction = phase.real*z.real-phase.imag*z.imag
        coarse = _difference(base, direction, bias, step)
        fine = _difference(base, direction, bias, step/2)
        result += phase.conjugate()*((4*fine-coarse)/3)
    return result*(2/len(PHASES))


def _filter(h, x, y, response, order=96):
    # Integrate the shifted lateral multiplier directly in polar coordinates
    # using the specified aperture. Tile wide rules to limit memory use.
    nodes, weights = roots_legendre(order)
    phi = np.pi*(np.arange(h.m)[:, None]/h.m + nodes/3)
    angle = np.deg2rad(h.c["angle"])
    q = h.c["critical_q"]*h.c["scale"]/h.c["cells"]
    first = q*np.cos(phi)
    result = response@h.local
    block=len(y) if order==96 else max(1,2**18//(order*h.m))
    for start in range(0,len(y),block):
        tile=slice(start,start+block)
        second=q*y[tile,None,None]*np.cos(phi-angle)
        for k,frequency in enumerate(x):
            d=.5*(frequency*first+second)**2
            if order>512:
                # Bound the omitted tails by .2 exp(-72) after averaging.
                active=d<72.
                z=d[active]
                pair=np.zeros_like(d)
                pair[active]=np.exp(-z)-np.exp(-9*z)
            else:
                pair=np.exp(-d)-np.exp(-9*d)
            diag=.1*(pair@weights)
            result[k,tile]+=response[k,tile]*diag
    return result


def action(a, u, shift, ix, iy, v, *, order=96):
    """Approximate the physical Jacobian action, including the leak term."""
    h, p = a.h, a.p
    ix, iy, v = np.asarray(ix), np.asarray(iy), np.asarray(v)
    sx, sy = map(float, shift)
    if h.c["kind"] != "even" or not (abs(sx) <= .5 and abs(sy) <= .5):
        raise ValueError("Expected the even kernel and shifts in [-1/2,1/2]")
    for idx in (ix, iy):
        if (idx.ndim != 1 or not 0 < idx.size <= p or idx.dtype.kind not in "iu"
                or not np.all(np.diff(idx) == 1)):
            raise ValueError("Expected consecutive integer Fourier indices")
    if (u.shape != (h.n, h.n, h.m) or v.shape != (ix.size, iy.size, h.m)
            or not np.isrealobj(u) or not np.isrealobj(v)
            or not np.isfinite(u).all() or not np.isfinite(v).all()):
        raise ValueError("Expected real finite field and matching Fourier coefficients")

    grid = np.arange(p)*2*np.pi/p
    carrier = np.exp(1j*(sx*grid[:, None]+sy*grid[None, :]))
    mask = np.ix_(ix % p, iy % p)
    pieces = [slice(k, k+CHUNK) for k in range(0, h.m, CHUNK)]
    # A single amplitude for all orientations keeps the angular mixing linear.
    peak = max(np.max(abs(_envelope(v[:, :, part], mask, carrier))) for part in pieces)
    if not peak > 0.:
        raise ValueError("Expected a nonzero direction")
    step = STEP/peak
    response = np.empty(v.shape, dtype=complex)
    for part in pieces:
        base = resample(resample(u[:, :, part], p, axis=0), p, axis=1)
        z = _envelope(v[:, :, part], mask, carrier)
        diff = _sample(base, z, h.bias, step)
        diff *= carrier.conj()[:, :, None]
        response[:, :, part] = fft2(diff, axes=(0, 1), norm="forward", overwrite_x=True)[mask]
        del base, z, diff
    return a.mu*_filter(h, ix+sx, iy+sy, response, order)-v


def probe(a, u, shift, ix, iy, v, rate, *, order=96):
    """Compare the active Fourier response with rate times the supplied vector."""
    if np.ndim(rate) or np.iscomplexobj(rate) or not np.isfinite(rate):
        raise ValueError("Expected a finite real rate")
    if np.iscomplexobj(v):
        raise ValueError("Expected real Fourier coefficients")
    v = np.asarray(v, dtype=float)
    rhs = action(a, u, shift, ix, iy, v, order=order)
    norm = np.linalg.norm(v)
    observed = np.vdot(v, rhs).real/norm**2
    return dict(finite_difference_residual=float(np.linalg.norm(rhs-rate*v)/norm),
                observed_rate=float(observed), rate_error=float(abs(observed-rate)),
                imaginary_residual=float(np.linalg.norm(rhs.imag)/norm),
                max_perturbation=STEP, phase_pairs=len(PHASES), richardson_ratio=2)
