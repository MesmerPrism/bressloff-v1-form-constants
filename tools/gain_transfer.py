"""Transfer the selected weak feedback setting to the full questionnaire grids."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from coupled_growth import operators
from gain_field import select
from temporal import ROOT, compile_solver, compare, drive, inputs


def rate(exe, hz, n, params, duty):
    k, ge, gi, h2 = operators()
    # With r = sqrt(g/2), the standard gain-2 solver on symbols r*h
    # evolves (e,i,r*q). Undo this coordinate change before the SVD.
    r=np.sqrt(params["gain"]/2)
    if not np.isfinite(r) or r<=0:
        raise ValueError("Positive feedback required for this coordinate change")
    modes=np.stack((ge,gi,r*np.sqrt(h2)),axis=1)[1:]
    y=params["tonic"]+params["drive"]/.8*drive(hz,n,"baseline","native",duty)
    payload=np.r_[hz,n,len(y),y,modes.ravel()]
    out=subprocess.run([str(exe)],input=" ".join(map(str,payload)),text=True,
                       check=True,stdout=subprocess.PIPE)
    v=np.fromstring(out.stdout,sep=" ").reshape(len(modes),10)
    # Solver rows hold responses to unit initial states, hence the transpose.
    scale=np.array([1.,1.,r])
    mat=v[:,1:].reshape(-1,3,3)*scale[:,None]/scale[None,:]
    gain=np.linalg.svd(mat,compute_uv=False)[:,0]
    rates=(v[:,0]+np.log(gain))/4
    idx=int(rates.argmax())
    return dict(hz=hz,steps=n,rate=float(rates[idx]),mode=k[idx+1].tolist())


def report():
    params=select(json.loads((ROOT/"reports/gain-window.json").read_bytes()))
    datasets=inputs()
    with tempfile.TemporaryDirectory() as tmp:
        exe=compile_solver(Path(tmp))
        for group in datasets.values():
            hz=group["hz"]
            values=[]
            for f in hz:
                n=max(128,round(1000/f))
                a,b=[rate(exe,f,m,params,group["duty"]) for m in (n,2*n)]
                values.append(dict(**b,coarse_rate=a["rate"]))
            summary=compare(hz,[v["rate"] for v in values],group["observed"])
            print(summary,np.round([v["rate"] for v in values],3))
            mean=params["tonic"]+params["drive"]/.8*float(drive(10,4096,"baseline","native",group["duty"]).mean())
            const=dict(params,drive=0.,tonic=mean)
            dc=[rate(exe,10,n,const,None)["rate"] for n in (200,400)]
            group.update(**summary,points=values,dc_rate=dc[1],dc_coarse_rate=dc[0],
                         dc_input=mean,max_change=max(abs(v["rate"]-v["coarse_rate"]) for v in values),
                         flips=sum(int((v["rate"]>0)!=(v["coarse_rate"]>0)) for v in values))
    return dict(format="orientation-gain-transfer-v1",model_family="rule_orientation_reduced_hybrid",
                source_key="coupled_protocol_v1_hewitt_2026_amaya_2023",
                implementation_status="exploratory_selected_gain",public_claim_level="diagnostic",
                rights_status="generated_metrics_and_group_means_only",calibration_claim_allowed=False,
                parameters=params,datasets=datasets)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.write_text(json.dumps(report(),indent=2,allow_nan=False)+"\n",
                        encoding="utf-8",newline="\n")
