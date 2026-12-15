"""Pair square-like episodes across spatial refinement and period changes."""
import argparse
from collections import Counter
import json
from math import log1p
from pathlib import Path
from statistics import median

import bressloff_emergence as em
import bressloff_transients as tr


# (samples per side, physical period / critical wavelength)
CASES = {"primary": (9, 1.), "refined": (13, 1.), "shorter": (9, .95), "longer": (9, 1.05)}


def summarize(primary, runs):
    """Pair by field and seed. A single qualifying observation counts, even at span zero."""
    def index(rows):
        result = {(row.get("kind"), row["seed"]): row for row in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate field and seed")
        return result

    ref, current = index(primary), index(runs)
    if ref.keys() != current.keys():
        raise ValueError("Unpaired field or seed")

    def longest(rows):
        return {key: max(w["span"] for w in row["windows"])
                for key, row in rows.items() if row["windows"]}

    before, after = longest(ref), longest(current)
    common = before.keys() & after.keys()
    lost = len(before) - len(common)
    gained = len(after) - len(common)
    deltas = [after[key] - before[key] for key in common]
    endpoints = Counter(row["final"]["family"] for row in runs)
    return dict(count=len(runs), ever=len(after),
                through_end=sum(any(w["through_end"] for w in r["windows"]) for r in runs),
                rolls=endpoints["roll"], endpoints=dict(endpoints),
                median_longest_span=median(after.values()) if after else None,
                both=len(common), lost=lost, gained=gained, disagreements=lost+gained,
                endpoint_disagreements=sum(ref[k]["final"]["family"] != current[k]["final"]["family"]
                                           for k in ref),
                median_span_delta=median(deltas) if deltas else None,
                max_abs_span_delta=max(map(abs, deltas), default=None))


def trial(kind, test, seeds, end):
    n, factor = CASES[test]
    c = em.setup(kind, 90, n=n, scale=1/factor)
    # Reuse the primary detector, omitting preview fields for all four conditions.
    result = tr.trial("grid", c, em.EPS, seeds, end)
    mu = c["critical_mu"] * (1 + em.EPS)
    rate = mu * next(em.star(c))[-1] - 1
    h = result["dt"] * rate
    growth_times = end / result["dt"] * log1p(h + .5*h*h)
    return dict(test=test, kind=kind, n=n, period_factor=factor, mu=mu,
                fundamental_q=c["critical_q"]*c["scale"], linear_rate=rate,
                growth_times=growth_times, runs=result["runs"])


def report(seeds=tr.SEEDS, end=1800):
    trials = []
    pooled = {test: [] for test in CASES}
    for kind in em.KINDS:
        primary = trial(kind, "primary", seeds, end)
        for test in CASES:
            row = primary if test == "primary" else trial(kind, test, seeds, end)
            row["summary"] = summarize(primary["runs"], row["runs"])
            pooled[test].extend(dict(kind=kind, **run) for run in row["runs"])
            trials.append(row)
    totals = {test: summarize(pooled["primary"], runs) for test, runs in pooled.items()}
    return dict(format="bressloff-episode-grid-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="paired_square_episode_sensitivity",
                public_claim_level="diagnostic", rights_status="generated metrics only",
                calibration_claim_allowed=False, end=end, dt=1., sample_interval=tr.INTERVAL,
                excess=em.EPS, noise_sd=1e-4, thresholds=dict(rms=tr.RMS_MIN,
                star_share=tr.SHARE_MIN, balance=tr.BALANCE_MIN), totals=totals, trials=trials)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data = report()
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",
                        encoding="utf-8", newline="\n")
    for name, summary in data["totals"].items():
        print(name, summary)
