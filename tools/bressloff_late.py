"""Longer integrations on the unresolved hexagonal branches, without restarting from a fitted pattern."""
import argparse
import json
from pathlib import Path
from bressloff_emergence import EPS,run,setup,SEEDS


def report():
    trials=[]
    for kind in ("odd","even"):
        for n,bias,seeds in [(9,0.,SEEDS),(13,0.,SEEDS[:2]),(9,.12,SEEDS[:2]),(9,-.12,SEEDS[:2])]:
            c=setup(kind,120,n=n,bias=bias)
            runs=run(c,EPS,seeds,end=12000)
            print(kind,n,bias,[(x["family"],round(x["last_change"],4)) for x in runs],flush=True)
            trials.append(dict(domain=c,runs=runs))
    return dict(format="bressloff-late-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",implementation_status="extended_hexagonal_sensitivity",
                public_claim_level="diagnostic",rights_status="generated fields and metrics only",
                calibration_claim_allowed=False,excess=EPS,end=12000,dt=1.,trials=trials)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.write_text(json.dumps(report(),indent=2,allow_nan=False)+"\n",
                        encoding="utf-8",newline="\n")
