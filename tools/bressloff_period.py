"""Matched grid and period checks of spontaneous fields on tripled 120-degree cells."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import bressloff_emergence as em
import bressloff_match as match
from bressloff_twomode import Sheet
import numpy as np


SEEDS = (11, 23)
TIMES = (1800, 3000, 6000, 9000, 12000)
PERIODS = (1., .95, 1.05)


def domain(kind, n, factor):
    if n not in (9, 13) or factor not in PERIODS or kind not in ("odd", "even"):
        raise ValueError("Invalid comparison")
    return em.setup(kind, 120, n=n, cells=3, scale=1/factor)


def stationary(kind, n, factor):
    if factor not in PERIODS:
        raise ValueError("Invalid period")
    return Sheet(kind, n, 24, em.EPS, scale=1/factor)


def observe(c, u, coarse, fine, kernel):
    turn, phase = match.align(c, u)
    ref = match.sample(fine, c, turn, phase)
    old = match.sample(coarse, c, turn, phase)
    amp = sorted(match.amplitudes(c, u), reverse=True)
    power = np.mean((u-u.mean(axis=(0, 1)))**2)
    mu = c["critical_mu"]*(1+em.EPS)
    return dict(rotation_deg=turn*120, phases_rad=phase.tolist(), amplitudes=amp,
                pair_share=float(2*(amp[0]**2+amp[1]**2)/power),
                third_ratio=amp[2]/amp[0], balance=amp[1]/amp[0],
                reference_delta=match.relative(old-ref, ref),
                field_rhs=match.residual(u, kernel, mu),
                target_rhs=match.residual(ref, kernel, mu), **match.distance(u, ref))


def trial(settings):
    kind, n, factor = settings
    c = domain(kind, n, factor)
    kernel = em.build(c)
    mu = c["critical_mu"]*(1+em.EPS)
    refs, residuals = [], []
    for size in (16, 20):
        s = stationary(kind, size, factor)
        cell, hist = s.solve()
        if abs(s.amplitudes(cell)[0]) < .04 or abs(s.amplitudes(cell)[2]) > 1.e-10:
            raise ArithmeticError("Lost stationary pair")
        refs.append(cell)
        residuals.append(hist[-1])
    u = em.initial(c, SEEDS)
    runs = [dict(seed=seed, trace=[]) for seed in SEEDS]
    for t in range(1, TIMES[-1]+1):
        u = em.step(u, kernel, mu, 1., 0.)
        if t in TIMES:
            for field, row in zip(u, runs):
                row["trace"].append(dict(time=t, **observe(c, field, *refs, kernel)))
                if t == TIMES[-1]:
                    row["field"] = em.preview(field)
    print(kind, n, factor, [r["trace"][-1]["relative_l2"] for r in runs], flush=True)
    return dict(domain=c, n=n, kind=kind, period_factor=factor, mu=mu,
                linear_rate=mu*s.axes[0][3]-1., stationary_residuals=residuals, runs=runs)


def verify(rows, baseline):
    checked = 0
    for t in baseline["trials"]:
        row = next(x for x in rows if x["period_factor"] == 1 and x["n"] == 9
                   and x["kind"] == t["domain"]["kind"])
        for new, old in zip(row["runs"], t["runs"], strict=True):
            if new["seed"] != old["seed"]:
                raise ValueError("Seed mismatch")
            for a,b in zip(new["trace"], old["trace"], strict=True):
                if a["time"] != b["time"] or a["rotation_deg"] != b["rotation_deg"]:
                    raise ValueError("Checkpoint mismatch")
                for key in ("relative_l2","field_rhs","target_rhs","reference_delta"):
                    if not np.isclose(a[key], b[key], rtol=1.e-6, atol=1.e-11):
                        raise ValueError(f"Mismatch at {a['time']} in {key}")
                checked += 1
    if checked != 20:
        raise ValueError("Missing comparisons")
    return checked


def report(baseline, jobs):
    cases = [(k,n,p) for p in PERIODS for n in (13,9) for k in ("odd","even")]
    if jobs == 1:
        rows = list(map(trial,cases))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(trial, cases))
    return dict(format="bressloff-period-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="paired grid and period sensitivity",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated fields and metrics only", excess=em.EPS, dt=1.,
                reference_grids=[16,20], matched_checkpoints=verify(rows,baseline), trials=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--jobs",type=int,choices=(1,2,3,4),default=1)
    cli.add_argument("--reference",type=Path,default=Path(__file__).resolve().parents[1]
                     /"reports"/"bressloff-match.json")
    args = cli.parse_args()
    data = report(json.loads(args.reference.read_bytes()), args.jobs)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
