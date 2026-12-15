"""Continue tripled domains to 12,000 time units, checking the archived intermediate state."""
import argparse
import json
from pathlib import Path

import bressloff_emergence as em
from bressloff_domains import measure
import numpy as np


def amplitudes(c, u):
    coeff = em.projection(em.spectrum(u[None], c), list(em.star(c)))[0]
    return (abs(coeff)/np.sqrt(c["m"])).tolist()


def compare(c, u, reference):
    stats = measure(c, u)
    if (em.preview(u)["xy_i8"] != reference["field"].get("xy_i8")
            or any(not np.isclose(reference["trace"][-1][k], stats[k], rtol=1e-7, atol=1e-12)
                   for k in ("star_share", "rms", "ring_share"))):
        raise ValueError("Mismatch at 1800")


def extend(t):
    c = t["domain"]
    if t["end"] != 1800 or t["dt"] != 1 or c["bias"] != 0:
        raise ValueError("Unexpected baseline")
    u = em.initial(c, [r["seed"] for r in t["runs"]])
    k = em.build(c)
    mu = c["critical_mu"]*(1 + t["excess"])
    rows = [dict(seed=r["seed"], trace=[]) for r in t["runs"]]
    checkpoints = (1800, 3000, 6000, 9000, 12000)
    for time in range(1, checkpoints[-1]+1):
        u = em.step(u, k, mu, 1., 0.)
        if time+200 in checkpoints:
            prev = u.copy()
        if time not in checkpoints:
            continue
        for j, row in enumerate(rows):
            if time == 1800:
                compare(c, u[j], t["runs"][j])
            stats = measure(c, u[j], save_map=time == checkpoints[-1])
            change = float(np.linalg.norm(u[j]-prev[j])/np.linalg.norm(u[j]))
            if time == checkpoints[-1]:
                row.update(field=em.preview(u[j]), local_xy_i8=stats.pop("local_xy_i8"),
                           radial_q_share=stats.pop("radial_q_share"), last_change=change)
            row["trace"].append(dict(time=time, amplitudes=amplitudes(c, u[j]),
                                     last_change=change, **stats))
    return dict(t, runs=rows, end=checkpoints[-1])


def report(ref):
    trials = []
    for t in ref["trials"]:
        trial = extend(t)
        trials.append(trial)
        for row in trial["runs"]:
            last = row["trace"][-1]
            print(t["domain"]["kind"], t["domain"]["angle"], row["seed"], last["peak"]["mode"],
                  last["peak"]["share"], last["amplitudes"], last["last_change"], flush=True)
    return dict(ref, format="bressloff-relaxation-v1", trials=trials,
                implementation_status="late tripled cell diagnostics",
                reference="bressloff-domains-v1", intermediate_time=1800)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reference", type=Path, default=Path(__file__).resolve().parents[1]
                     / "reports" / "bressloff-domains.json")
    args = cli.parse_args()
    data = report(json.loads(args.reference.read_bytes()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
