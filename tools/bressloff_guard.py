"""Randomized polynomial tests on the three compression vertices."""
import argparse
import json
from pathlib import Path
import numpy as np
from bressloff_annulus import Compression,VERTICES,RADIUS
import bressloff_gaps as g
from bressloff_gaps import s,w

SEEDS=[42133276425537,190833805439039,6045622405617]
LOWER=-1.02
UPPER=-.00162
THRESHOLD=-.0015
DEGREE=1728


def recurrence(action,project,initial,n):
    def step(v):
        return project((2*action(v)-(LOWER+UPPER)*v)/(UPPER-LOWER))
    prev=project(initial)
    v=step(prev)
    for k in range(2,n+1):
        prev,v=v,2*step(v)-prev
        if k%300==0:
            print(k,np.linalg.norm(v),flush=True)
        if not np.all(np.isfinite(v)):
            raise ArithmeticError("Nonfinite polynomial")
    return v


def measure(f,index):
    i,j=VERTICES[index]
    shift=(i*RADIUS,j*RADIUS)
    op=Compression(f,shift)
    def action(v):
        return s.Sector.action(op,v.reshape(op.shape)).ravel()-v
    seed=SEEDS[index]
    initial=np.random.default_rng(seed).standard_normal(op.t.shape[1])
    v=recurrence(action,op.project,initial,DEGREE)
    return dict(index=index,shift=list(shift),degree=DEGREE,seed=seed,
                start=float(np.linalg.norm(initial)),end=float(np.linalg.norm(v)),
                weighted=float(np.sqrt(v@op.weight(v))),overlap=float(np.linalg.norm(op.st@v)))


def assemble(rows):
    if len(rows)!=3:
        raise ValueError("Need three independent measurements")
    ref=w.read("annulus")["vertices"]
    for i,r in enumerate(rows):
        if (r["index"]!=i or r["shift"]!=ref[i]["shift"] or r["seed"]!=SEEDS[i]
                or r["degree"]!=DEGREE or not 0<r["weighted"]<1.e4
                or not 0<r["end"]<1.e4 or not 0<=r["overlap"]<1.e-7):
            raise ValueError("Check polynomial test")
    delta=2*(THRESHOLD-UPPER)/(UPPER-LOWER)
    amplification=float(np.cosh(DEGREE*np.arccosh(1+delta)))
    defect=1.e-9
    factor=float(np.sqrt(2/(np.pi*.60)))
    return dict(format="bressloff-guard-v1",model_family="bressloff_orientation_hypercolumn",
        source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
        rights_status="generated summary metrics only",calibration_claim_allowed=False,
        implementation_status="Gaussian Chebyshev checks on the translation complement at three shifts",
        public_claim_level="conditional numerical diagnostic",n=99,p=297,m=48,aperture_nodes=96,
        kind="even",cell_degrees=120,bias=.01,excess=.10,kernel="finite",
        vertices=rows,lower=LOWER,upper=UPPER,threshold=THRESHOLD,amplification=amplification,
        min_slope=.60,assumed_step_error=defect,ideal_miss_union=3*factor*1.e4/amplification,
        conditional_miss_union=3*factor*(1.e4/amplification+defect*(1+1/delta)))


def report(work):
    return assemble([json.loads((work/f"guard-{i}.json").read_bytes()) for i in range(3)])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--index",type=int,choices=[0,1,2])
    cli.add_argument("--assemble",action="store_true")
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    if not args.assemble:
        if not args.states:
            cli.error("Supply --states to run the polynomial tests")
        f=s.load(args.states,99)
        for i in range(3) if args.index is None else [args.index]:
            s.op.st.arc.write(args.work/f"guard-{i}.json",measure(f,i))
    elif not args.out:
        cli.error("--out is needed to assemble the report")
    if args.out:
        s.op.st.arc.write(args.out,report(args.work))
