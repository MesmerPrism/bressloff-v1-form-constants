"""Orientation refinement of three linear tests on the corrected Figure 38 restart."""
import argparse
import json
from pathlib import Path

import numpy as np
import bressloff_sectors as s
from bressloff_sector_probe import probe


N=99
P=297
D=128
PAIRS=((0,0),(1,0),(2,1))


def read(stem):
    return json.loads((s.b.ROOT/f"reports/bressloff-{stem}.json").read_bytes())


def even(v):
    """Joint spatial inversion on consecutive centered odd Fourier indices."""
    return .5*(v+v[::-1,::-1])


class Restricted(s.Sector):
    def action(self,v):
        # The zero on the odd complement lies below the leading positive
        # shifted eigenvalue. The unit leak is subtracted after the solve.
        return even(super().action(even(v)))


def metadata(m,pair):
    i,j=pair
    return dict(m=m,d=D if i or j else 1,i=i,j=j,restriction="none" if i or j else "inversion-even")


def measure(field,pair):
    shift=tuple(x/D for x in pair)
    restricted=pair==(0,0)
    blk=(Restricted if restricted else s.Sector)(field,shift)
    rate,err,v=blk.leading()
    row=metadata(field.a.h.m,pair)
    if restricted:
        row["odd_leak"]=float(np.linalg.norm(v-even(v)))
        if not row["odd_leak"]<1.e-10:
            raise ArithmeticError("Unexpected odd component")
    check=probe(field.a,field.u,shift,blk.ix,blk.iy,v,rate)
    if not check["finite_difference_residual"]<1.e-8:
        raise ArithmeticError(check)
    row.update(rate=rate,eigen_residual=err,**check)
    row["sign"]=s.spec.sign(row)
    return row


def reference(m):
    data=read("bandwidth")
    if (data["format"],data["excess"],data["kind"],data["kernel"],data["bias"],data["cell_degrees"])!=(
            "bressloff-bandwidth-v1",.10,"even","finite",.01,120):
        raise ValueError("Unexpected stationary problem")
    ref,=[r for r in data["rows"] if (r["n"],r["m"],r["p"],r["aperture_nodes"])==(N,m,P,96)]
    return ref


def load(states,m):
    ref=reference(m)
    u=np.load(states/(ref["key"]+".npy"),allow_pickle=False)
    a=s.op.Padded(s.b.Hexagon("even",N,m),P)
    obs=s.spec.observe(a,u)
    s.spec.check_reference(obs,ref["field"])
    if abs(a.mu-ref["mu"])>1.e-13 or abs(a.h.c["critical_q"]-ref["q"])>1.e-7:
        raise ValueError("Different geometry or gain")
    field=s.Field(a,u)
    # Every case uses the same n by n Fourier band. Save the convolution
    # once, and free the dense slope and its transform before Arnoldi.
    field.symbol(u.shape)
    del field.c,field.slope
    return field


def new_rows(states,m,checkpoint=None):
    f=load(states,m)
    rows=[]
    for pair in PAIRS:
        print(m,pair,flush=True)
        row=measure(f,pair)
        rows.append(row)
        print(row,flush=True)
        if checkpoint is not None:
            s.op.st.arc.write(checkpoint/f"angles-{m}-{pair[0]}-{pair[1]}.json",row)
    return rows


def archived():
    previous=read("oversample-stability")
    sectors=read("sectors")
    for d in (previous,sectors):
        if (d["m"],d["excess"],d["kind"],d["kernel"],d["bias"],d["cell_degrees"])!=(48,.10,"even","finite",.01,120):
            raise ValueError("Unexpected baseline conditions")
    base,=[r for r in previous["rows"] if (r["n"],r["p"],r["name"])==(N,P,"restart")]
    s.spec.check_reference(base["field"],reference(48)["field"])
    rows=[dict(**metadata(48,PAIRS[0]),**base["even"])]
    for i,j in PAIRS[1:]:
        item,=[r for r in sectors["rows"] if (r["n"],r["p"],r["d"],r["i"],r["j"])==(N,P,D,i,j)]
        rows.append(dict(metadata(48,(i,j)),**{k:v for k,v in item.items() if k not in ("n","p")}))
    return rows


def report(rows):
    by_key={(r["m"],r["i"],r["j"]):r for r in rows}
    keys=[(m,i,j) for m in (48,72,96) for i,j in PAIRS]
    if len(rows)!=len(keys) or set(by_key)!=set(keys):
        raise ValueError("Missing or repeated angular case")
    if [by_key[48,*pair] for pair in PAIRS]!=archived():
        raise ValueError("Different archived reference")
    for r in rows:
        meta=metadata(r["m"],(r["i"],r["j"]))
        if (not meta.items()<=r.items() or not np.isfinite(r["rate"]) or
                not 0<=r["eigen_residual"]<1.e-9 or not 0<=r["finite_difference_residual"]<1.e-8
                or r["sign"]!=s.spec.sign(r)):
            raise ValueError("Unresolved orientation comparison")
        if r["m"]!=48:
            if r["d"]==1 and not 0<=r["odd_leak"]<1.e-10:
                raise ValueError("Wrong inversion subspace")
            if not abs(r["rate"]-r["observed_rate"])<=r["finite_difference_residual"]+1.e-14:
                raise ValueError("Inconsistent nonlinear probe")
    changes=[]
    for lo,hi in ((48,72),(72,96)):
        for pair in PAIRS:
            a,c=by_key[lo,*pair],by_key[hi,*pair]
            both_negative=a["sign"]==c["sign"]=="negative"
            changes.append(dict(**metadata(hi,pair),previous_m=lo,rate_change=c["rate"]-a["rate"],
                                decay_relative_change=c["rate"]/a["rate"]-1 if both_negative else None))
    params=[]
    for m in (48,72,96):
        ref=reference(m)
        params.append(dict(m=m,key=ref["key"],q=ref["q"],mu=ref["mu"],ratio=ref["field"]["ratio"],
                           stationary_residual=ref["field"]["residual"]))
    return dict(format="bressloff-orientation-stability-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="orientation refinement of one-cell even and two long-wave growth rates",
                public_claim_level="conditional numerical diagnostic",calibration_claim_allowed=False,
                rights_status="generated summary metrics only",kind="even",kernel="finite",bias=.01,
                cell_degrees=120,excess=.10,n=N,p=P,aperture_nodes=96,seed=42,solver_tolerance=2.e-11,
                references=["bressloff-bandwidth-v1","bressloff-oversample-stability-v1","bressloff-sectors-v1"],
                sign_rule="unresolved within ten times the larger eigenpair or finite difference residual",
                parameters=params,changes=changes,rows=[by_key[k] for k in keys])


def study(states):
    rows=archived()
    for m in (72,96):
        rows.extend(new_rows(states,m))
    return report(rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states",required=True,type=Path,help="Extracted Figure38-bandwidth-fields.zip")
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    s.op.st.arc.write(args.out,study(args.states))
