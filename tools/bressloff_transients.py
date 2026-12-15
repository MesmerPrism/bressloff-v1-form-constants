"""Sample spontaneous square-like episodes on a single square lattice cell."""
import argparse
import json
from pathlib import Path

import bressloff_emergence as em
import numpy as np


SEEDS = em.SEEDS + tuple(range(54, 82))
INTERVAL = 10
RMS_MIN, SHARE_MIN, BALANCE_MIN = .05, .8, .8


def qualifies(rms, share, balance, floor=RMS_MIN, ratio=BALANCE_MIN):
    return (rms >= floor) & (share >= SHARE_MIN) & (balance >= ratio)


def windows(mask, interval):
    """Report spans between observed samples, with no interpolation across gaps."""
    boundaries = np.flatnonzero(np.diff(np.asarray([False, *mask, False], dtype=int)))
    return [dict(first=int(start)*interval, last=int(stop-1)*interval,
                 span=int(stop-start-1)*interval, through_end=bool(stop == len(mask)))
            for start, stop in boundaries.reshape(-1, 2)]


def trial(test, c, excess, seeds, end):
    if c["angle"] != 90 or c["cells"] != 1 or end <= 0 or end % INTERVAL:
        raise ValueError("Expected a single square cell and complete sample intervals")
    u = em.initial(c, seeds)
    k, axes = em.build(c), list(em.star(c))
    mu = c["critical_mu"]*(1 + excess)
    observations = []
    fields = {}
    for time in range(0, end + 1, INTERVAL):
        if time:
            for _ in range(INTERVAL):
                u = em.step(u, k, mu, 1., c["bias"])
        _, coeff, _, spatial, share = em.sample(c, u, axes)
        amps = np.abs(coeff)/np.sqrt(c["m"])
        balance = amps.min(axis=1)/np.maximum(amps.max(axis=1), 1e-50)
        rms = np.sqrt(spatial/c["m"])
        if not np.isfinite([rms, share, balance]).all():
            raise ArithmeticError("Nonfinite field diagnostics")
        observations.append((rms, share, balance))
        if test == "primary":
            for i in np.flatnonzero(qualifies(rms, share, balance)):
                fields[i, time] = em.preview(u[i])

    rms, share, balance = np.asarray(observations).transpose(1, 0, 2)
    mask = qualifies(rms, share, balance)
    runs, spans = [], []
    example = None
    longest = -1
    for i, seed in enumerate(seeds):
        periods = windows(mask[:, i], INTERVAL)
        family = em.classify(amps[i], 90)
        if rms[-1, i] < .001:
            family = "unresolved"
        elif share[-1, i] < SHARE_MIN:
            family = "off-star"

        def metrics(time, label):
            j = time//INTERVAL
            return dict(time=time, family=label, rms=float(rms[j, i]), star_share=float(share[j, i]),
                        balance=float(balance[j, i]))

        final = metrics(end, family)
        runs.append(dict(seed=seed, windows=periods, final=final))
        if not periods:
            continue
        episode = max(periods, key=lambda x: x["span"])
        spans.append(episode["span"])
        if test == "primary" and episode["span"] > longest:
            longest = episode["span"]
            first, last = episode["first"], episode["last"]
            middle = first + (last-first)//(2*INTERVAL)*INTERVAL
            frames = [dict(**metrics(t, "square"), field=fields[i, t])
                      for t in sorted({first, middle, last} - {end})]
            frames.append(dict(**final, field=em.preview(u[i])))
            example = dict(seed=seed, frames=frames)

    summary = dict(ever=len(spans), through_end=int(mask[-1].sum()),
                   median_longest_span=float(np.median(spans)) if spans else None,
                   rolls=sum(run["final"]["family"] == "roll" for run in runs),
                   ever_rms_001=int(qualifies(rms, share, balance, floor=.001).any(axis=0).sum()),
                   ever_balance_90=int(qualifies(rms, share, balance, ratio=.90).any(axis=0).sum()))
    return dict(test=test, domain=c, excess=excess, end=end, dt=1., runs=runs,
                summary=summary, example=example)


def report():
    trials = []
    for kind in em.KINDS:
        for label, eps, end in (("below", -em.EPS, 400), ("primary", em.EPS, 1800),
                                ("stronger", 2*em.EPS, 900)):
            row = trial(label, em.setup(kind, 90), eps, SEEDS, end)
            print(kind, label, row["summary"], flush=True)
            trials.append(row)
    return dict(format="bressloff-transients-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="single_square_from_noise",
                public_claim_level="diagnostic", rights_status="generated fields and metrics only",
                calibration_claim_allowed=False, sample_interval=INTERVAL, noise_sd=1e-4,
                thresholds=dict(rms=RMS_MIN, star_share=SHARE_MIN, balance=BALANCE_MIN),
                trials=trials)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.write_text(json.dumps(report(), indent=2, allow_nan=False)+"\n",
                        encoding="utf-8", newline="\n")
