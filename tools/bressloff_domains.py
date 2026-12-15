"""Reintegrate tripled periodic cells and resolve power outside the original star."""
import argparse
import base64
import json
from pathlib import Path

import bressloff_emergence as em
import numpy as np


def angular_share(angle, weights):
    bins = np.floor(np.rad2deg(angle) / 15 + .5).astype(int) % 12
    counts = np.bincount(bins.ravel(), weights.ravel(), minlength=12)
    return (counts / max(counts.sum(), 1e-50)).tolist()


def tensor(z, x, y, q):
    # Gradients in physical coordinates. Average dyadics across channels,
    # then smooth periodically with an isotropic Gaussian of sigma lambda/4.
    def gradient(k):
        return np.fft.ifft2(1j*k[..., None]*z, axes=(0, 1)).real

    def smooth(a):
        filt = np.exp(-.5 * (np.pi / (2*q))**2 * (x*x + y*y))
        return np.fft.ifft2(np.fft.fft2(a.sum(axis=-1)) * filt)

    g = gradient(x) + 1j*gradient(y)
    anisotropy = smooth(g*g)
    energy = smooth(abs(g)**2).real
    return anisotropy / np.maximum(energy, 1e-50), energy


def measure(c, u, save_map=False):
    n, q = c["n"], c["critical_q"]
    freq = np.rint(np.fft.fftfreq(n)*n)
    x, y = em.wave(c, *np.meshgrid(freq, freq, indexing="ij"))
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    z, _, power, spatial, share = em.sample(c, u[None], list(em.star(c)))
    if spatial[0] <= 1e-50:
        raise ValueError("No nonuniform power")
    p = power[0] / spatial[0]
    peak = em.dominant(c, p, z[0])
    peak["share"] = float(2*p.max())
    local, energy = tensor(z[0], x, y, q)
    distance = abs(radius / q - 1)
    result = dict(rms=float(np.sqrt(spatial[0]/c["m"])), star_share=float(share[0]),
                  peak=peak, mean_q=float((radius*p).sum()),
                  narrow_share=float(p[distance <= .05].sum()),
                  ring_share=float(p[distance <= .10].sum()),
                  wide_share=float(p[distance <= .15].sum()),
                  angular_share=angular_share(angle, p),
                  global_coherence=float(abs((p*np.exp(2j*angle)).sum())),
                  local_coherence=float(np.average(abs(local), weights=energy)),
                  local_angular_share=angular_share(.5*np.angle(local), energy*abs(local)))
    if save_map:
        raw = np.rint(127*np.stack((local.real, local.imag), axis=-1)).astype(np.int8)
        result["local_xy_i8"] = base64.b64encode(raw.tobytes()).decode("ascii")
        # Collapse equal-length modes into shells, including the high-q tail.
        shells, bins = np.unique(np.round(radius.ravel(), 10), return_inverse=True)
        weights = np.bincount(bins, p.ravel())
        result["radial_q_share"] = [[float(a), float(b)] for a, b in zip(shells, weights) if a]
    return result


def integrate(c, seeds, end=1800):
    u = em.initial(c, seeds)
    k = em.build(c)
    mu = c["critical_mu"]*(1 + em.EPS)
    rows = [dict(seed=s, trace=[]) for s in seeds]
    for t in range(end+1):
        if t == end-200:
            prev = u.copy()
        if t in (0, 32, 200, 600, 1200, end-200, end):
            for j, row in enumerate(rows):
                stats = measure(c, u[j], save_map=t == end)
                if t == end:
                    row.update(field=em.preview(u[j]), local_xy_i8=stats.pop("local_xy_i8"),
                               radial_q_share=stats.pop("radial_q_share"),
                               last_change=float(np.linalg.norm(u[j]-prev[j]) / np.linalg.norm(u[j])))
                row["trace"].append(dict(time=t, **stats))
        if t < end:
            u = em.step(u, k, mu, 1., c["bias"])
    return rows


def matches(row, ref):
    trace = row["trace"]
    return (row["seed"] == ref["seed"]
            and [r["time"] for r in trace] == ref["times"]
            and row["field"]["xy_i8"] == ref["field"]["xy_i8"]
            and trace[-1]["peak"]["mode"] == ref["dominant"]["mode"]
            and np.allclose([r["rms"] for r in trace] + [trace[-1]["star_share"],
                             row["last_change"], row["field"]["scale"]],
                            ref["rms"] + [ref["star_share"], ref["last_change"],
                                          ref["field"]["scale"]], rtol=1e-7, atol=1e-12))


def report(reference):
    original = json.loads(reference.read_text(encoding="utf-8"))
    refs = {(t["domain"]["kind"], r["seed"]): r for t in original["trials"]
            if t["test"] == "larger" for r in t["runs"]}
    trials = []
    for angle, kinds in [(90, em.KINDS), (120, ("odd", "even"))]:
        for kind in kinds:
            c = em.setup(kind, angle, cells=3)
            runs = integrate(c, em.SEEDS[:2])
            for row in runs:
                row["reference_match"] = None
                if angle == 90:
                    row["reference_match"] = matches(row, refs[kind, row["seed"]])
                    if not row["reference_match"]:
                        raise ValueError(f"Emergence mismatch for {kind} seed {row['seed']}")
                r = row["trace"][-1]
                print(angle, kind, row["seed"], r["peak"]["mode"],
                      *(round(x, 5) for x in (r["peak"]["q"], r["star_share"], r["ring_share"],
                        r["global_coherence"], r["local_coherence"], row["last_change"])), flush=True)
            trials.append(dict(domain=c, runs=runs, excess=em.EPS, end=1800, dt=1.))
    return dict(format="bressloff-domains-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="tripled_cell_diagnostics",
                public_claim_level="diagnostic", rights_status="generated fields and metrics only",
                calibration_claim_allowed=False, angular_centers_deg=list(range(0, 180, 15)),
                relative_bandwidths=[.05, .10, .15], local_sigma_wavelengths=.25, trials=trials)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reference", type=Path, default=Path(__file__).resolve().parents[1]
                     / "reports" / "bressloff-emergence.json")
    args = cli.parse_args()
    args.out.write_text(json.dumps(report(args.reference), indent=2, allow_nan=False)+"\n",
                        encoding="utf-8", newline="\n")
