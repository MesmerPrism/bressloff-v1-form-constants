"""Finite-time nonlinear orientation-field trajectories at matched aperture onsets."""
import argparse
import json
from pathlib import Path

# Import first to set the single-threaded BLAS environment before NumPy loads.
import bressloff_emergence as e
import bressloff_aperture as a
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
M = 48
SEEDS = (11, 37)
TIMES = (0, 32, 200, 600, 1200, 1600, 1800)
STAR = ((1, 0), (0, 1), (-1, -1))
PARITIES = ("even", "odd")
EXCESS = .01


def cell(n, q):
    if n < 9 or n % 2 == 0:
        raise ValueError("Require odd grid of at least nine sites per axis")
    return dict(angle=120, n=n, m=M, cells=1, scale=1., kernel="finite", critical_q=q)


def peak(width):
    peaks = [a._refined_maximum(M, width, p)[0][:2] for p in PARITIES]
    gain, q = max(peaks)
    parity = "both" if abs(peaks[0][0]-peaks[1][0]) < 1e-12 else PARITIES[peaks.index((gain, q))]
    return dict(degrees=width, parity=parity, q=q, gain=gain, mu=(1+EXCESS)/gain)


def operator(c, width):
    """Use native 96-node integration at finite widths and exact limiting symbols."""
    n = c["n"]
    offsets, weights = e.spread()
    if width == 0:
        offsets, weights = np.array([0.]), np.array([1.])
    phi = np.arange(M)[:, None]*np.pi/M + offsets*(width/60)
    cosine, sine = np.cos(phi), np.sin(phi)

    def diagonal(x, y):
        if width == 90:
            return np.broadcast_to(e.lateral("bulk", M, x, y), (M,))
        z = .5*(x*cosine + y*sine)**2
        return .2*((np.exp(-z)-np.exp(-9*z)) @ weights)

    d = np.array([[diagonal(*e.wave(c, i, j)) for j in range(n//2+1)]
                  for i in np.rint(np.fft.fftfreq(n)*n)])
    return e.local(M, "finite"), d


def interpolate(u, n):
    return e.resample(e.resample(u, n, axis=1), n, axis=2)


def initial(n):
    base = 1e-4*np.stack([np.random.default_rng(s).standard_normal((9, 9, M)) for s in SEEDS])
    base -= base.mean(axis=(1, 2, 3), keepdims=True)
    return base if n == 9 else interpolate(base, n)


def basis(row):
    # Three reciprocal vectors at 0, 120 and 240 degrees, modulo 180 degrees.
    vectors = [a._branch_value(M, row["q"], row["degrees"], p)[1] for p in PARITIES]
    return np.stack([np.roll(vectors, shift, axis=1) for shift in (0, 32, 16)], axis=1)


def snapshot(u, c, axes, parity, time):
    z = e.spectrum(u, c)
    star = np.stack([z[:, i, j] for i, j in STAR], axis=1)
    proj = np.einsum("sij,bij->sbi", star, axes)
    power = (abs(proj)**2).sum(axis=-1)
    leading = power.sum(axis=-1) if parity == "both" else power[:, PARITIES.index(parity)]
    wave = (abs(star)**2).sum(axis=-1)
    z[:, 0, 0] = 0
    spatial = (abs(z)**2).sum(axis=(1, 2, 3))
    return [dict(time=time, leading_norm=float(np.sqrt(leading[k])),
                 rms=float(np.sqrt(spatial[k]/M)),
                 star_share=float(2*wave[k].sum()/spatial[k]),
                 power_split=(wave[k]/wave[k].sum()).tolist(),
                 even_fraction=float(power[k, 0]/power[k].sum()))
            for k in range(len(u))]


def relative(u, ref):
    return np.sqrt(((u-ref)**2).sum(axis=(1, 2, 3))/(ref**2).sum(axis=(1, 2, 3)))


def run(c, kernel, row, axes, dt):
    u = initial(c["n"])
    traces = [[] for _ in SEEDS]
    prev = 0
    for t in TIMES:
        for _ in range(round((t-prev)/dt)):
            u = e.step(u, kernel, row["mu"], dt, 0.)
        prev = t
        if t == TIMES[-2]:
            before = u
        for trace, sample in zip(traces, snapshot(u, c, axes, row["parity"], t)):
            trace.append(sample)
    runs = []
    for trace, drift in zip(traces, relative(u, before)):
        growth = np.log(trace[1]["leading_norm"]/trace[0]["leading_norm"])/TIMES[1]
        runs.append(dict(growth=float(growth), last_change=float(drift), trajectory=trace))
    return runs, u


def experiment(width):
    row = peak(width)
    axes = basis(row)
    coarse, fine, finest = [cell(n, row["q"]) for n in (9, 13, 17)]
    kernels = [operator(c, width) for c in (coarse, fine, finest)]
    peaks = [np.linalg.eigvalsh(w + np.eye(M)*d[..., None]).max() for w, d in kernels]
    row["linear_error"] = float(max(abs(g-row["gain"]) for g in peaks[:2]))
    row["finest_linear_error"] = float(abs(peaks[2]-row["gain"]))
    if max(row["linear_error"], row["finest_linear_error"]) > 1e-10:
        raise ValueError("Lattice and onset gains do not match")
    base, u = run(coarse, kernels[0], row, axes, 1.)
    half, v = run(coarse, kernels[0], row, axes, .5)
    wider, z = run(fine, kernels[1], row, axes, 1.)
    refined, f = run(finest, kernels[2], row, axes, 1.)
    dt_change = relative(u, v)
    grid_change = relative(interpolate(u, 13), z)
    grid_change_13_17 = relative(interpolate(z, 17), f)
    row["pairs"] = [dict(seed=s, base=base[k], half_step=half[k], wider=wider[k],
                         dt_change=float(dt_change[k]), grid_change=float(grid_change[k]),
                         finest=refined[k], grid_change_13_17=float(grid_change_13_17[k]))
                    for k, s in enumerate(SEEDS)]
    return row


def report():
    rows = [experiment(w) for w in a.ANGLES]
    q = next(row["q"] for row in rows if row["degrees"] == 60)
    error = max(np.max(abs(x-y)) for c in (cell(9, q), cell(13, q), cell(17, q))
                for x, y in zip(operator(c, 60), e.build(dict(c, kind="even"))))
    return dict(format="bressloff-aperture-runs-v1",
                model_family="bressloff_orientation_hypercolumn", source_key="bressloff-2001",
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="finite_time_nonlinear_diagnostic",
                public_claim_level="paired one-cell trajectories only",
                rights_status="generated metrics only", calibration_claim_allowed=False,
                global_stability_claim=False, orientations=M, lattice_angle=120,
                noise_sd=1e-4, nonlinearity="tanh", bias=0., excess=EXCESS,
                scheme="explicit midpoint", star=STAR, base=dict(n=9, dt=1.),
                half_step=dict(n=9, dt=.5), wider=dict(n=13, dt=1.), finest=dict(n=17, dt=1.),
                native_60_operator_error=float(error), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report(), indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
