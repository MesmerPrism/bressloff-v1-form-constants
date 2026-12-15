"""Direct periodic shooting for localized forcing and a kernel convention audit."""
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import LinearOperator, gmres

from nicks_localized import PANELS, symbol


PERIOD = 2*np.pi/60


def spectral_bound(slope):
    return slope*.75*4**(-1/3)


def norm(u):
    return float(np.max(np.abs(u)))


class Field:
    """Cell centers along x and periodic samples along y as in localized_validation."""
    def __init__(self, nx, ny, law="remark"):
        self.law = law
        self.x = (np.arange(nx)+.5)*20/nx-10
        self.drive = (self.x[:, None] >= 5)
        self.static = (~self.drive)*np.cos(2*np.pi*np.arange(ny)/ny)
        q2 = fftfreq(nx, 20/nx)[:, None]**2 + rfftfreq(ny, 1/ny)**2
        self.gain = np.exp(-.16*q2)-np.exp(-.64*q2)
        self.slope, self.cap = {"remark": (3, 1.), "caption": (1, 3.),
                                "linear": (1, np.inf)}[law]
        self.floor = -np.inf if law == "linear" else -1.5

    def kernel(self, v):
        return irfft2(self.gain*rfft2(v), s=v.shape)

    def start(self, seed, projected=None):
        # Average just the sinusoidal transfer analytically. This selects
        # an initial state only. The shooting solve uses the full drive.
        u = self.static.copy() if projected is None else projected.copy()
        if seed and projected is None:
            u += seed*np.cos(2*np.pi*(self.x[:, None]-7.5))*self.drive
        amplitude = self.slope / np.hypot(1, 60)
        for step in range(5000):
            s = self.slope*u
            rate = np.clip(s, self.floor, self.cap)
            for edge, sign in ((self.floor, 1), (self.cap, -1)):
                mask = self.drive & (abs(s-edge) < amplitude)
                d = np.abs(s[mask]-edge)/amplitude
                rate[mask] += sign*amplitude*(np.sqrt(1-d*d)-d*np.arccos(d))/np.pi
            change = self.static - u + self.kernel(rate)
            if norm(change) < 1e-8:
                break
            u += change
        return u, step+1, norm(change)

    def rhs(self, v, w):
        s = self.slope*(v + self.drive*w)
        rate = np.clip(s, self.floor, self.cap)
        return self.static - v + self.kernel(rate), ((s > self.floor) & (s < self.cap))

    def period(self, initial, steps):
        """RK4 in v after subtracting the exact periodic response to cos(60t)."""
        h = PERIOD/steps
        phase = np.arange(2*steps+1)*np.pi/steps
        wave = (np.cos(phase)+60*np.sin(phase))/3601
        slope = np.zeros_like(initial)
        profile = []
        v = initial.copy()
        for j in range(0, 2*steps, 2):
            profile.append(v.mean(axis=1)+wave[j]*self.drive[:, 0])
            k1, d1 = self.rhs(v, wave[j])
            k2, d2 = self.rhs(v+h*k1/2, wave[j+1])
            k3, d3 = self.rhs(v+h*k2/2, wave[j+1])
            k4, d4 = self.rhs(v+h*k3, wave[j+2])
            v += (h/6)*(k1+2*k2+2*k3+k4)
            slope += d1 + 2*d2 + 2*d3 + d4
        amp = 2*abs(np.fft.rfft(profile, axis=0)[1])/steps
        return v-initial, slope*(self.slope/(6*steps)), amp

    def correction(self, defect, slope):
        """Approximate Newton matrix for (v - P(v))/T using cycle-mean slopes."""
        def action(z):
            return z-self.kernel(slope*z.reshape(slope.shape)).ravel()

        matrix = LinearOperator((slope.size,)*2, matvec=action, dtype=float)
        change, info = gmres(matrix, (defect/PERIOD).ravel(), rtol=1e-6,
                             restart=48, maxiter=5)
        if info:
            raise ArithmeticError(f"Unresolved Newton correction, GMRES status {info}")
        return change.reshape(slope.shape)


def solve(field, steps, seed=0., initial=None, projected=None):
    if initial is None:
        u, count, residual = field.start(seed, projected)
    else:
        u, count, residual = initial.copy(), 0, None
    history = []
    for iteration in range(21):
        defect, slope, _ = field.period(u, steps)
        history.append(norm(defect))
        if history[-1] < 2e-12 or iteration == 20:
            break
        u += field.correction(defect, slope)
    check, _, amp = field.period(u, 2*steps)
    x = field.x
    return u, dict(law=field.law, nx=u.shape[0], ny=u.shape[1], steps=steps, seed=seed,
                   averaged_start_iterations=count, averaged_start_residual=residual,
                   shooting_history=history, closure=history[-1],
                   verification_closure=norm(check),
                   verified=history[-1]<1e-10 and norm(check)<1e-8,
                   uniqueness_certified=spectral_bound(field.slope)<1,
                   far_field_amplitude=float(amp[np.argmin(abs(x-7.5))]),
                   static_side_leakage=float(amp[(x>4.5)&(x<5)].mean()))


def nicks_gain(lx, n, ly=None):
    """Compare periodic symbol, sampled nearest image and sampled image sum."""
    ly = lx if ly is None else ly
    x = fftfreq(n, 1/lx)[:, None]
    y = fftfreq(n, 1/ly)
    dx, dy = lx/n, ly/n
    k = 2*np.pi*np.hypot(fftfreq(n, dx)[:, None], rfftfreq(n, dy))
    exact = symbol(k, .8)

    def contribution(i, j):
        r = np.hypot(x+i*lx, y+j*ly)
        return (np.exp(-r/.8)/.8**2 - np.exp(-r))*dx*dy

    sampled = contribution(0, 0)
    kernel = sampled.copy()
    # Include images to at least 30 exponential decay lengths.
    ni, nj = int(np.ceil(30/lx+.5)), int(np.ceil(30/ly+.5))
    for i in range(-ni, ni+1):
        for j in range(-nj, nj+1):
            if i or j:
                kernel += contribution(i, j)
    nearest, periodized = rfft2(sampled), rfft2(kernel)
    dc = float(nearest[0, 0].real)
    nearest[0, 0] = 0
    return dict(nx=n, lx=lx, ly=ly, analytic_max=norm(exact), sampled_dc=dc,
                sampled_nonconstant_max=norm(nearest),
                centered_decay_margin=.5-.5*norm(nearest),
                sampled_difference_margin=.5-.5*max(abs(dc), norm(nearest)),
                periodized_difference_margin=.5-.5*norm(periodized),
                periodized_dc=float(periodized[0, 0].real),
                periodized_symbol_error=norm(periodized-exact))


def compare(a, b):
    delta = a-b
    return dict(linf=norm(delta), rms=float(np.sqrt(np.mean(delta**2))))


def project(state, coarse, fine):
    """Interpolate only the smooth recurrent component between nested grids."""
    i, j = np.indices(fine.static.shape)
    return fine.static + map_coordinates(state-coarse.static, (i/2-.25, j/2),
                                         mode="grid-wrap")


def metadata(family, key):
    return dict(model_family=family, source_key=key,
                implementation_status="independent_numerical_probe",
                public_claim_level="diagnostic", rights_status="generated_metrics_only",
                calibration_claim_allowed=False)


def bolelli():
    rows, branches, grids = [], [], []
    previous, first = {}, {}
    for nx in (320, 640):
        baseline = None
        for seed in (0., .3):
            field = Field(nx, nx//20)
            state = None
            for steps in (24, 96, 384):
                last = state
                state, row = solve(field, steps, seed, initial=last)
                if last is not None:
                    row["temporal_change"] = compare(state, last)
                rows.append(row)
            if baseline is None:
                baseline = state
            else:
                branches.append(dict(nx=nx, **compare(state, baseline)))
            if seed in previous:
                # Average adjacent fine x centers to the original cell center,
                # and use the coincident y nodes. Both masks align exactly.
                aligned = .5*(state[::2, ::2]+state[1::2, ::2])
                grids.append(dict(seed=seed, **compare(aligned, previous[seed])))
            else:
                first[seed] = state
            previous[seed] = state
    continuation = []
    for seed, state in first.items():
        coarse = Field(320, 16)
        for nx in (640, 1280):
            fine = Field(nx, nx//20)
            warm = project(state, coarse, fine)
            state, row = solve(fine, 96, seed, projected=warm)
            row["spatial_change_from_interpolant"] = compare(state, warm)
            if nx == 640:
                row["change_from_fresh_start"] = compare(state, previous[seed])
            continuation.append(row)
            coarse = fine
    controls = [solve(Field(320, 16, law), 96)[1] for law in ("caption", "linear")]
    return dict(**metadata("bolelli_time_periodic_input", "bolelli_prandi_2025"),
                frequency=60, spatial_frequency=1, domain=[20, 1],
                source="https://doi.org/10.1007/s10851-025-01257-7",
                caption_lipschitz_gain=spectral_bound(1), remark_lipschitz_gain=spectral_bound(3),
                controls=controls, shooting=rows, branch_separation=branches,
                spatial_change=grids, continuation=continuation)


def nicks():
    return dict(**metadata("spatial_forcing_orthogonal_response", "nicks-et-al-2021"),
                source="https://doi.org/10.1137/20M1366885",
                sigma=.8, sigmoid_steepness=2, drive_bound=.5,
                author_implementation_verified=False,
                conventions=[dict(panel=name, **nicks_gain(lx, n, ly))
                             for name, _, _, lx, ly, _ in PANELS for n in (128, 256, 512)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--section", choices=("all", "bolelli", "nicks"), default="all")
    args = parser.parse_args()
    report = dict(format="driven-resolution-v1",
                  **metadata("driven_neural_fields", "driven_resolution"))
    for key, evaluate in (("bolelli", bolelli), ("nicks", nicks)):
        if args.section in ("all", key):
            report[key] = evaluate()
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(data+"\n", encoding="utf-8", newline="\n")
    else:
        print(data)


if __name__ == "__main__":
    main()
