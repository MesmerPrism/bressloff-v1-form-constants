"""Local stability at fixed gain on tripled cells of different physical lengths."""
import argparse
import json
from pathlib import Path

from bressloff_period import stationary, PERIODS, em
from bressloff_sidebands import Block, sectors, probe


def analyze(kind, n, factor):
    s = stationary(kind, n, factor)
    u, hist = s.solve()
    eigen, error = s.spectrum(u)
    if max(r["residual"] for r in eigen) > 1.e-9:
        raise ArithmeticError("Unresolved eigensystem")
    shape = max(r["rate"] for r in eigen if r["translation_share"] < .5)
    rates = []
    best = None
    for i, j in sectors(3):
        block = Block(s, u, 3, i, j)
        rate, err, vector = block.leading()
        rates.append(dict(residue=[i,j], rate=rate, residual=err))
        if best is None or rate > best[0]:
            best = rate, block, vector
    rate, block, vector = best
    return dict(kind=kind, n=n, period_factor=factor, mu=s.mu, residual=hist[-1],
                translation_residual=error, shape_rate=shape, side_rate=rate,
                leading=max(rate, shape), sectors=rates, probe=probe(block,u,vector,rate))


def report():
    trials = [analyze(k,n,p) for p in PERIODS for k in ("odd","even") for n in (12,16)]
    return dict(format="bressloff-detuning-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="local stability at fixed gain",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated metrics only", excess=em.EPS, cells=3, orientations=24, trials=trials)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    data = report()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
