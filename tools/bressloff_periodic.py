"""Uniform periodic input as a separate model-time extension of the spectral benchmark."""
import argparse
import json
from pathlib import Path

from bressloff_emergence import (EPS, build, initial, projection, sample, setup, spectrum,
                                star, step, symbol, wave)
import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.integrate import quad
from scipy.optimize import brentq


ROOT = Path(__file__).resolve().parents[1]
PERIODS = (4., 8., 16.)
STEPS = (.125, .0625, .03125)
AMPLITUDE = .25
MATCHED = .15


def periodic_step(u, kernel, mu, t, dt, amplitude, period):
    """Explicit midpoint, with the input evaluated at both stage times."""
    local, diag = kernel

    def rhs(state, time):
        y = np.tanh(state)
        spatial = irfft2(rfft2(y, axes=(1, 2))*diag, s=y.shape[1:3], axes=(1, 2))
        return -state+mu*(spatial+y@local)+amplitude*np.cos(2*np.pi*time/period)

    return u+dt*rhs(u+dt*.5*rhs(u, t), t+.5*dt)


def orbit(t, amplitude, period):
    """Exact uniform solution for centered tanh with zero constant kernel mode."""
    omega = 2*np.pi/period
    return amplitude*(np.cos(omega*t)+omega*np.sin(omega*t))/(1.+omega**2)


def predict(excess, amplitude, period):
    """Mean critical-mode exponent over a cycle, in inverse decay times."""
    peak = amplitude/np.hypot(1., 2*np.pi/period)
    integral, err = quad(lambda x: 1./np.cosh(peak*np.cos(x))**2, 0., np.pi/2,
                         epsabs=1e-13, epsrel=1e-13)
    if err > 1e-11:
        raise ArithmeticError("Unresolved cycle average")
    return float((1.+excess)*(2/np.pi)*integral-1.)


def domain(kind):
    if kind not in ("even", "odd"):
        raise ValueError("This extension uses the wrapped contoured benchmark")
    c = setup(kind, 120)
    if abs(symbol(kind, c["m"], 0., 0.).sum(axis=1)).max() > 1e-12:
        raise ArithmeticError("Uniform response is no longer a passive mode")
    return c


def control(kind, reference):
    """Pair every update with the original benchmark, then check saved observables."""
    c = domain(kind)
    base = next(t for t in reference["trials"] if t["test"] == "primary"
                and t["domain"]["kind"] == kind and t["domain"]["angle"] == 120)
    seeds = [r["seed"] for r in base["runs"]]
    dt, end = base["dt"], base["end"]
    k = build(c)
    mu = c["critical_mu"]*(1.+EPS)
    axes = list(star(c))
    a = initial(c, seeds)
    b = a.copy()
    field_error = 0.
    traces = []
    times = base["runs"][0]["times"]
    for i in range(round(end/dt)+1):
        t = i*dt
        if t in times:
            _, coeff, _, energy, _ = sample(c, b, axes)
            traces.append(np.sqrt(energy/c["m"]))
        if t < end:
            a = step(a, k, mu, dt, c["bias"])
            b = periodic_step(b, k, mu, t, dt, 0., 8.)
            field_error = max(field_error, float(abs(b-a).max()))
    rms = np.array([r["rms"] for r in base["runs"]])
    amps = np.array([r["amplitudes"] for r in base["runs"]])
    if field_error != 0. or not np.isfinite(b).all():
        raise ArithmeticError("Zero-drive trajectories diverged")
    return dict(kind=kind, seeds=seeds, dt=dt, end=end, excess=EPS,
                max_field_error=field_error, checkpoints=len(times),
                saved_rms_error=float(abs(rms-np.array(traces).T).max()),
                saved_amplitude_error=float(abs(amps-abs(coeff)/np.sqrt(c["m"])).max()))


def trial(kind, excess, amplitude, period, dt, probe=1e-5):
    """Estimate growth from opposite small perturbations about the exact orbit."""
    c = domain(kind)
    k = build(c)
    mu = c["critical_mu"]*(1.+excess)
    end = max(PERIODS)
    if min(dt, period, probe) <= 0. or end % period or period % dt:
        raise ValueError("Use whole periods with integer steps")
    axis = next(star(c))
    phase = 2*np.pi*np.arange(c["n"])/c["n"]
    mode = np.broadcast_to(np.cos(phase[:, None, None])*axis[2]*np.sqrt(c["m"]),
                           (c["n"], c["n"], c["m"]))
    pair = orbit(0., amplitude, period)+probe*np.stack((mode, -mode))

    def projected(x):
        return abs(projection(spectrum(x[:1]-x[1:], c), [axis])[0, 0])

    start = projected(pair)
    orbit_error = 0.
    for i in range(round(end/dt)):
        pair = periodic_step(pair, k, mu, i*dt, dt, amplitude, period)
        orbit_error = max(orbit_error, abs(pair.mean()-orbit((i+1)*dt, amplitude, period)))
    rate = float(np.log(projected(pair)/start)/end)
    exact = predict(excess, amplitude, period)
    return dict(kind=kind, excess=excess, amplitude=float(amplitude), period=period,
                orbit_peak=float(amplitude/np.hypot(1., 2*np.pi/period)), dt=dt, end=end,
                probe=probe, predicted_rate=exact, observed_rate=rate,
                rate_error=abs(exact-rate), orbit_error=float(orbit_error))


def report(reference):
    source = json.loads(reference.read_bytes())
    controls, rows = [], []
    for kind in ("even", "odd"):
        control_row = control(kind, source)
        c = domain(kind)
        indices = np.rint(np.fft.fftfreq(c["n"])*c["n"])
        top = max(np.linalg.eigvalsh(symbol(kind, c["m"], *wave(c, i, j)))[-1]
                  for i in indices for j in indices)
        control_row["critical_gain_error"] = float(abs(c["critical_mu"]*top-1.))
        controls.append(control_row)
        for label, e in (("fixed_input", -EPS), ("fixed_input", EPS), ("fixed_orbit", EPS)):
            for p in PERIODS:
                a = AMPLITUDE if label == "fixed_input" else MATCHED*np.hypot(1., 2*np.pi/p)
                for dt in STEPS:
                    rows.append(dict(protocol=label, **trial(kind, e, a, p, dt)))
        print(kind, len(rows), flush=True)
    root = brentq(lambda p: predict(EPS, AMPLITUDE, p), min(PERIODS), max(PERIODS))
    return dict(format="bressloff-periodic-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="independent periodic-input extension",
                public_claim_level="theoretical model-time stability diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                benchmark="bressloff-emergence-v1, wrapped 120-degree primary cell",
                input="uniform additive A cos(2 pi t/T)", time="decay time units",
                excess="mu/mu_c - 1", response="centered tanh", n=9, m=24,
                crossing=dict(excess=EPS, amplitude=AMPLITUDE, period=root),
                controls=controls, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reference", type=Path, default=ROOT/"reports/bressloff-emergence.json")
    args = cli.parse_args()
    data = report(args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
