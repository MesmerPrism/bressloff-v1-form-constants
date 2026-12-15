"""Independent finite-field diagnostics with explicit conventions per model."""
from __future__ import annotations

import math

import numpy as np
from scipy.fft import fft, fftfreq, irfft2, rfft2, rfftfreq
from scipy.integrate import solve_ivp
from scipy.special import expit

# Panel, driven side, forcing wavevector axis, Lx, Ly, g.
PANELS = (
    ("10a", "left", "y", 33.06, 31.42, 0.0),
    ("10b", "left", "x", 62.84, 6.20, 0.14),
    ("10c", "right", "y", 45.46, 44.00, 0.0),
    ("10d", "right", "x", 62.84, 4.14, 0.14),
)


def symbol(k, sigma):
    return 2*math.pi*((1+(sigma*k)**2)**-1.5-(1+k*k)**-1.5)


def peak_k(sigma):
    p = sigma**0.8
    return math.sqrt((1-p)/(p-sigma*sigma))


def norm_bound():
    k = peak_k(0.8)
    peak = symbol(k, 0.8)
    return dict(peak_symbol=peak, peak_k=k, dc=symbol(0.0, 0.8),
                sigmoid_lipschitz=0.5, max_drive=0.5, decay_margin=1-0.5-0.5*peak,
                minimum_gain_to_lose_bound=1/peak, minimum_mu_to_lose_bound=2/peak,
                minimum_drive_to_lose_bound=1-peak/2)


def phase_speed(times, coeffs, k):
    magnitude = np.abs(coeffs)
    if k <= 0 or np.min(magnitude) < 1e-9 or np.min(magnitude) < 0.9*np.max(magnitude):
        return None
    t = np.asarray(times)
    phase = np.unwrap(np.angle(coeffs))
    slope, intercept = np.polyfit(t, phase, 1)
    if np.max(np.abs(phase-(slope*t+intercept))) > 0.15:
        return None
    return float(-slope/k)


def nicks_run(panel, n, horizon=128, *, frequency_scale=1.0, seed=17, rtol=1e-6,
              gain=1.0, drive=0.5, multiplier="analytic"):
    """Use a periodic analytic spectral multiplier and RK45 independently of Rust."""
    name, side, axis, lx, ly, g = panel
    dx, dy = lx/n, ly/n
    x = (np.arange(n)[None,:]-n/2)*dx
    y = (np.arange(n)[:,None]-n/2)*dy
    left = x < 0
    mask = left if side == "left" else ~left
    length, coord = (lx, x) if axis == "x" else (ly, y)
    kf = 2*math.pi*round(2*peak_k(0.8)*frequency_scale*length/(2*math.pi))/length
    forcing = drive*mask*np.cos(kf*coord)
    freqs = np.hypot(fftfreq(n, dy)[:,None], rfftfreq(n, dx)[None,:])
    kernel = gain*symbol(2*np.pi*freqs, 0.8)
    # Minimum-image quadrature is a sensitivity test. Its DC gain need
    # not vanish on a narrow periodic domain.
    if multiplier == "sampled":
        radius = np.hypot(x, y)
        sampled = np.exp(-radius/0.8)/0.8**2 - np.exp(-radius)
        kernel = gain*rfft2(np.fft.ifftshift(sampled)).real*dx*dy
    grid = (n, n)
    initial = np.random.default_rng(seed).uniform(-0.001, 0.001, grid)
    state = np.r_[initial.ravel(), np.zeros(n*n)] if g else initial.ravel()
    initial_energy = np.mean(initial**2)/2
    margin = 1-drive-0.5*abs(kernel).max()
    rate = 2*min(margin, 0.1) if g else 2*margin
    balanced = abs(kernel[0,0]) < 1e-12
    checks = []

    def rhs(t, flat):
        u = flat[:n*n].reshape(grid)
        a = flat[n*n:].reshape(grid) if g else 0
        recurrent = irfft2(kernel*rfft2(expit(2*(u-0.05))), s=grid)
        du = (forcing-1)*u + recurrent-g*a
        if balanced:
            # E' <= -margin mean(u²) - g mean(a²)
            checks.append(float(np.mean(u*du+g*a*(u-a)+margin*u*u+g*a*a)))
        if g:
            return np.r_[du.ravel(), ((u-a)/10).ravel()]
        return du.ravel()

    times = np.linspace(0, horizon, 33)
    sol = solve_ivp(rhs, (0, horizon), state, t_eval=times, method="RK45",
                    rtol=rtol, atol=1e-13)
    if not sol.success:
        raise ArithmeticError(sol.message)
    u = sol.y[:n*n].T.reshape((-1,n,n))
    a = sol.y[n*n:,-1] if g else 0
    energy = float(np.mean(u[-1]**2)/2 + 5*g*np.mean(a*a))
    # Force varies along one axis. Test stripes varying along the other.
    outside = u[:,:,~mask[0]]
    along = outside.mean(axis=1 if axis=="y" else 2)
    modes = np.fft.rfft(along,axis=1)/along.shape[1]
    idx = np.argmax(abs(modes[-1,1:]))+1
    k = idx*2*np.pi/(lx/2 if axis=="y" else ly)
    # A rotating transient under strict energy decay is not a sustained wave.
    speed = None if balanced and margin > 0 else phase_speed(times[-9:], modes[-9:,idx], k)
    return dict(panel=name, n=n, horizon=horizon, seed=seed, rtol=rtol,
                frequency_scale=frequency_scale, extent=[lx,ly], adaptation_gain=g,
                forced_half=side, wavevector_axis=axis,
                gain=gain, drive=drive, multiplier=multiplier, kf=kf,
                dc=float(kernel[0,0]), discrete_peak=float(abs(kernel).max()),
                initial_energy=float(initial_energy), final_energy=energy,
                final_rms=float(np.mean(u[-1]**2)**0.5),
                energy_upper_bound=float(initial_energy*math.exp(-rate*horizon)) if balanced and rate>0 else None,
                max_energy_derivative_defect=max(checks,default=None),
                unforced_orthogonal_rms=float(along[-1].std()),
                sustained_phase_speed=speed,
                interpretation="decayed" if np.mean(u[-1]**2)**0.5<1e-9 else "finite response")


def field_report():
    return dict(
        method="Analytic periodic convolution and adaptive RK45, deterministic broadband initial activity, nearest periodic forcing mode. Unforced orthogonal activity is the standard deviation after averaging parallel to the test stripes.",
        energy_bound=norm_bound(),
        baseline=[nicks_run(p,n) for p in PANELS for n in (64,128,256)],
        sensitivity=[nicks_run(p,64,**change) for p in PANELS for change in (
            dict(frequency_scale=0.5), dict(frequency_scale=2), dict(seed=51),
            dict(rtol=1e-8), dict(multiplier="sampled"), dict(gain=3), dict(drive=0.9))],
        sensitivity_note="Counterfactual gain and drive changes and unbalanced minimal-image sampling are controls only. Null speed denotes no resolved sustained phase slope.")


# Table 1, Tamekue, Prandi & Chitour. Infinite m removes lower clipping.
# (figure, lambda, theta, m, alpha, sigma1, sigma2, kappa, mu, printed_mu0)
A, B, C = 1/(math.pi*math.sqrt(2)), 1/math.pi, math.sqrt(2)/math.pi
TABLE = (
    (10,0.4,5,0.2,0.5,A,B,1.2,1.5,1.92),
    (11,0.6,2,0.2,0.8,B,C,1,1.2,2),
    (12,1.25,3,0.5,1.5,A,B,1.2,1.5,1.92),
    (13,1,2,math.inf,5,B,C,1,1.2,2),
)


def kernel_l1(s1, s2, kappa):
    radius2 = 2*s1**2*s2**2*math.log(s2**2/(kappa*s1**2))/(s2**2-s1**2)
    return 1-kappa+2*(kappa*math.exp(-radius2/(2*s2*s2))-math.exp(-radius2/(2*s1*s1)))


def figure8_control():
    mu0 = 1/kernel_l1(B,C,1.2)
    return additive((8, 0.4, 5, 1, 1, B, C, 1.2, 0.99*mu0, None))


def additive(params, dx=0.01, *, m=None, alpha=None, width=20, iterations=100):
    """Compute the additive stationary iteration with periodized sampled DoGs."""
    figure, lam, theta, cap, slope, s1, s2, kappa, mu, printed_mu0 = params
    m = cap if m is None else m
    alpha = slope if alpha is None else alpha
    nx = round(width/dx)
    # Smallest exact sampled period of cos(2*pi*lambda*y).
    ny = next(i for i in range(1,10001) if abs(i*dx*lam-round(i*dx*lam)) < 1e-10)
    x = theta+(np.arange(nx)-nx//2)*dx
    y = np.arange(ny)*dx
    unforced_distance = (x-theta)*(1 if figure in (8,10,12) else -1)
    stimulus = (unforced_distance[:,None]<=0)*np.cos(2*np.pi*lam*y[None,:])
    limit = round(10/dx)
    shifts = np.arange(-limit,limit+1)

    def transfer(sigma):
        weights = dx*np.exp(-0.5*(shifts*dx/sigma)**2)/(sigma*math.sqrt(2*math.pi))
        sx = fft(np.bincount(shifts%nx, weights, minlength=nx)).real
        sy = fft(np.bincount(shifts%ny, weights, minlength=ny)).real
        return sx[:,None]*sy[None,:ny//2+1]

    kernel = transfer(s1)-kappa*transfer(s2)
    u = stimulus.copy()
    for iteration in range(iterations+1):
        next_u = stimulus + mu*irfft2(kernel*rfft2(np.clip(alpha*u,-m,1)),s=u.shape)
        if iteration < iterations:
            u = next_u
    defect = np.max(abs(next_u-u))
    selected = (unforced_distance>3*s2)&(unforced_distance<=4)
    output = u[selected]
    orthogonal = output.mean(axis=1)
    orthogonal_rms = float(orthogonal.std())
    original_rms = float(output.mean(axis=0).std())
    l1 = kernel_l1(s1,s2,kappa)
    return dict(figure=figure, frequency=lam, theta=theta, m=m if math.isfinite(m) else "infinity",
                alpha=alpha, sigma1=s1, sigma2=s2, kappa=kappa, mu=mu,
                driven_half="left" if figure in (8,10,12) else "right",
                printed_mu0=printed_mu0, equation_mu0=1/(alpha*l1), contraction=mu*alpha*l1<1,
                dx=dx, width=width, sampled_y_period=ny*dx, iterations=iterations,
                fixed_point_defect=float(defect), converged=bool(defect<1e-8),
                orthogonal_rms=orthogonal_rms, parallel_rms=original_rms,
                orthogonal_power=orthogonal_rms**2, parallel_power=original_rms**2,
                central_strip_rms=float(np.mean(output**2)**0.5))


def localized_report():
    return dict(model_family="localized_additive_billock_tsou", source_key="tamekue-prandi-chitour-localized-2025",
                implementation_status="finite periodic approximation", public_claim_level="equation-based comparison",
                rights_status="generated numeric data only", calibration_claim_allowed=False,
                method="Table 1 and section 5 iteration. Sampled Gaussian shifts to ±10, periodic x strip centered at theta, exact sampled y period. Mean-subtracted orthogonal and parallel line power in unforced strip from three inhibitory standard deviations to distance 4.",
                table1=[additive(p) for p in TABLE],
                figure8_odd=figure8_control(),
                figure13_long_run=additive(TABLE[-1],dx=0.02,iterations=1000),
                figure13_fine_long_run=additive(TABLE[-1],iterations=1000),
                grid_controls=[additive(p,dx=0.02) for p in TABLE],
                boundary_controls=[additive(p,width=30,dx=0.02) for p in TABLE],
                odd_controls=[additive(p,m=1,dx=0.02) for p in TABLE],
                clipping_sweep=[additive(TABLE[0],dx=0.02,m=m,alpha=alpha)
                                for m in (0,0.2,0.5,1,math.inf) for alpha in (0.25,0.5,0.8,1.5)])
