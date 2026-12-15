"""Separate spatial and axial refinement at the same physical parameters and shift."""
import argparse
import json
from pathlib import Path

import numpy as np
from bressloff_angular_defect import digest
from bressloff_angular_rate import Q, MU, BIAS, SHIFT
from bressloff_continuum import schedule
from bressloff_mode_transfer import ROOT, assess
from bressloff_rate_budget import differences
from bressloff_spatial_rates import BENCHMARK


def read(stem):
    return json.loads((ROOT / "reports" / f"bressloff-{stem}.json").read_bytes())


def compare(coarse, fine):
    a,b = fine["n"]-coarse["n"],fine["m"]-coarse["m"]
    if not ((a > 0 and b == 0) or (a == 0 and b > 0)):
        raise ValueError("refine one axis at a time")
    for record in (coarse,fine):
        if not (np.isfinite(record["rate"]) and
                0 <= record["residual"] <= record["radius"] < abs(record["rate"])):
            raise ValueError("invalid rate or error radius")
    def delta(key):
        return differences(coarse["rate"],fine["rate"],coarse[key],fine[key])
    return dict(axis="space" if a else "angle",sampled=delta("residual"),integrated=delta("radius"))


def endpoint(n,m,field,vector,pair):
    check = pair["independent_check"]
    rate = pair["shifted_rate"]
    if (len(pair["vector_sha256"])!=64 or len(field)!=64
            or not abs(pair["eigenvalue_two_I_plus_J"][1]) < 1e-12
            or not 0 <= check["physical_residual"] < 1e-11
            or not 0 <= check["metric_residual"] < 1e-11
            or not abs(pair["eigenvalue_two_I_plus_J"][0]-2-rate) < 1e-14):
        raise ValueError("failed eigenpair checks")
    return dict(n=n,m=m,field_sha256=field,vector_sha256=pair["vector_sha256"],
                vector=vector,rate=rate,residual=check["metric_residual"])


def integrate(record, root, source):
    field_path, vector_path = root/source, root/record["vector"]
    if (digest(field_path) != record["field_sha256"] or
            digest(vector_path) != record["vector_sha256"]):
        raise ValueError("field or vector differs from the verified solve")
    u,v = (np.load(p,allow_pickle=False,mmap_mode="r") for p in (field_path,vector_path))
    n,m = record["n"],record["m"]
    if u.shape != (n,n,m) or v.shape != u.shape or u.dtype != np.float64 or v.dtype != np.float64:
        raise ValueError("expected matched real arrays")
    nodes = schedule(Q,n)["nodes"]
    transfer = assess(u,v,record["residual"],order=nodes)
    return dict(**record,field=source,transfer=transfer,radius=transfer["transferred_radius"])


def inputs(label):
    if label=="315-neighbor":
        doc=read("spatial-pair")["neighbor"]
        row=endpoint(315,96,doc["input"]["sha256"],"Figure38-117/spatial_pair/neighbor-315.npy",doc["eigenpair"])
        return row,"Figure38-117/spatial_field/m96-315.npy"
    if label=="243-neighbor":
        doc=read("neighbor-243")
        field=read("angular-polish")["runs"]["243"]["field_sha256"]
        if doc["input"]["sha256"] != field or doc["aperture_nodes"] != schedule(Q,243)["nodes"]:
            raise ValueError("unmatched reference quadrature or field")
        row=endpoint(243,96,field,"Figure38-118/neighbor_243/neighbor-243-tight.npy",doc["eigenpair"])
        return row,"Figure38-115/m96-243.npy"
    if label=="351-neighbor":
        doc=read("spatial-modes-351")["neighbor"]
        row=endpoint(351,96,doc["input"]["sha256"],"Figure38-118/spatial_modes_351/neighbor-351.npy",doc["eigenpair"])
        return row,"Figure38-118/spatial_351/m96-351.npy"
    if label in ("120-first","120-neighbor"):
        field=read("angular-120")["output_sha256"]
        mode=label.split("-")[1]
        doc=read("angular-modes-120")[mode]
        if doc["input_sha256"]!=field:
            raise ValueError("angular pair used a different field")
        row=endpoint(243,120,field,f"Figure38-118/angular_modes_120/{mode}-120.npy",doc["eigenpair"])
        return row,"Figure38-118/angular_120/m120-243.npy"
    raise ValueError("unknown integration target")


def prior_first(n):
    if n==243:
        row, = (r for r in read("rate-budget")["rows"] if r["n"]==n)
        return dict(n=n,m=96,rate=row["rate"],residual=row["metric_residual"],
                    radius=row["transfer"]["total_radius"],field_sha256=row["field_sha256"],
                    vector_sha256=row["vector_sha256"])
    return spatial_first(n)


def spatial_first(n):
    document = read("spatial-pair" if n==315 else "spatial-modes-351")
    doc = document["first"]
    pair = doc["eigenpair"]
    budget = document["continuous_integrals"]
    if (budget["n"]!=n or budget["m"]!=96 or budget["aperture_nodes"]!=schedule(Q,n)["nodes"]
            or budget["original_metric_residual"]!=pair["independent_check"]["metric_residual"]):
        raise ValueError("unmatched first vector transfer")
    return dict(n=n,m=96,rate=pair["shifted_rate"],residual=budget["original_metric_residual"],
                radius=budget["transferred_radius"],field_sha256=doc["input"]["sha256"],
                vector_sha256=pair["vector_sha256"])


NEW = ("315-neighbor","243-neighbor","120-first","120-neighbor","351-neighbor")


def assemble(rows):
    for label in NEW:
        row,source = inputs(label)
        record = rows[label]
        t = record["transfer"]
        if (any(record[k] != v for k,v in row.items()) or record["field"]!=source
                or t["n"]!=row["n"] or t["m"]!=row["m"]
                or t["aperture_nodes"]!=schedule(Q,row["n"])["nodes"]
                or t["original_metric_residual"]!=row["residual"] or t["transferred_radius"]!=record["radius"]):
            raise ValueError("transfer data do not match the reported mode")
    rows = {k:rows[k] for k in NEW}
    for n in (243,315,351):
        rows[f"{n}-first"]=prior_first(n)
    comparisons = {}
    for axis,old,new in (("angular",243,120),("spatial",315,351)):
        comparisons[axis]={}
        for mode in ("first","neighbor"):
            a,b = rows[f"{old}-{mode}"],rows[f"{new}-{mode}"]
            for key,end in ((old,a),(new,b)):
                ref=rows[f"{key}-first"]
                if end["field_sha256"]!=ref["field_sha256"]:
                    raise ValueError("the pair used different stationary fields")
            comparisons[axis][mode] = compare(a,b)
    return dict(format="bressloff-refinement-budget-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",implementation_status="paired spatial and angular integration error budgets",
                public_claim_level="conditional numerical diagnostic",rights_status="generated summary metrics only",
                calibration_claim_allowed=False,stability_claim_allowed=False,shift=list(SHIFT),
                q=Q,mu=MU,bias=BIAS,benchmark=BENCHMARK,rows=rows,comparisons=comparisons,
                limits=["Each end uses its own corrected stationary field at one sampled shift.",
                        "Integration refers to the spatial response and aperture at finite angular resolution.",
                        "Residual bounds locate nearby eigenvalues without proving ordering or continuation.",
                        "No directed rounding, stationary error enclosure or continuum stability certificate."],
                reproducible_cli="python tools/bressloff_refinement_budget.py --root . --out replay/refinement-budget.json")


def run(root):
    rows = {}
    for label in NEW:
        item,field = inputs(label)
        rows[label] = integrate(item,root,field)
    return assemble(rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    summary = run(args.root)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
