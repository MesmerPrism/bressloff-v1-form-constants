"""Independent finite-time tangent test on the 32 by 32 periodic sheet."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import expit


def operators():
    # The kernel and tensor symbols are even under reflection and exchange
    # once combined in the feedback loop. Retain one octant including DC.
    k = np.array([(a,b) for a in range(17) for b in range(a+1)])
    x,y = (k*np.pi/16).T
    def gaussian(sigma):
        v = np.arange(-3*sigma,3*sigma+1)
        w = np.exp(-(v/sigma)**2)
        return np.prod(np.cos(k[:,:,None]*np.pi/16*v)@(w/w.sum()), axis=1)
    h2 = ((np.cos(2*x)-np.cos(2*y))**2+(np.sin(2*x)*np.sin(2*y))**2)/4
    return k, gaussian(2), gaussian(5), h2


def measure(hz,steps,seconds=4):
    k,ge,gi,h2 = operators()
    modes = len(k)
    # q is the component parallel to the tensor symbol. The orthogonal
    # orientation eigenvalue is -1/12 per ms and cannot destabilize the field.
    gain = np.repeat([0.,2.],modes)[:,None]
    exc,inh,h = [np.tile(v,2)[:,None] for v in (ge,gi,np.sqrt(h2))]
    dt = 1000/(hz*steps)
    pulse = .8*expit(50*(np.sin(np.arange(2*steps+1)*np.pi/steps)-.8))
    def rhs(u,v,stim):
        e,i = u
        a,b = expit([10*e-8.5*i+stim-2,12*e-3*i-3.5])
        base = np.array([(a-e)/10,(b-i)/20])
        de,di,dq = v
        x,y = exc*de,inh*di
        tangent = np.array([(a*(1-a)*(10*x-8.5*y+gain*h*dq)-de)/10,
                            (b*(1-b)*(12*x-3*y)-di)/20, (h*x-dq)/12])
        return base,tangent
    u = np.array([.2,.2])
    logs = np.zeros(2*modes)
    warm = round(hz*2)
    if seconds*hz != round(seconds*hz) or warm != hz*2:
        raise ValueError("Both intervals must span whole periods")
    for cycle in range(warm+round(seconds*hz)):
        if cycle in (0,warm):
            v = np.broadcast_to(np.eye(3)[:,None,:],(3,2*modes,3)).copy()
        for i in range(steps):
            ua,va=rhs(u,v,pulse[2*i])
            ub,vb=rhs(u+dt/2*ua,v+dt/2*va,pulse[2*i+1])
            uc,vc=rhs(u+dt/2*ub,v+dt/2*vb,pulse[2*i+1])
            ud,vd=rhs(u+dt*uc,v+dt*vc,pulse[2*i+2])
            u+=dt/6*(ua+2*ub+2*uc+ud)
            v+=dt/6*(va+2*vb+2*vc+vd)
        norm = np.sqrt((v*v).sum(axis=(0,2)))
        if cycle>=warm:
            logs+=np.log(norm)
        v/=norm[None,:,None]
    result = dict(frequency_hz=hz,steps_per_period=steps,measurement_s=seconds)
    for name,start,dim in [("rule",0,2),("coupled",modes,3)]:
        matrix=v[:dim,start:start+modes,:dim].transpose(1,0,2)
        sigma=np.linalg.svd(matrix,compute_uv=False)[:,0]
        rates=(logs[start:start+modes]+np.log(sigma))/seconds
        index=1+int(np.argmax(rates[1:]))
        result[name]=dict(mode=k[index].tolist(),rate_per_s=rates[index],
                          growing_octant_modes=int((rates[1:]>0).sum()))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    checks=[]
    for freq in (2.5,5,8,11,16,18,24,40,80):
        base=max(128,round(1000/freq))
        for n in (base,2*base):
            row=measure(freq,n)
            print(freq,n,[(tag,row[tag]["mode"],round(row[tag]["rate_per_s"],5))
                          for tag in ("rule","coupled")],flush=True)
            checks.append(row)
    report=dict(format="coupled-growth-v1",model_family="rule_orientation_reduced_hybrid",
                source_key="coupled_protocol_v1",implementation_status="independent_tangent_test",
                public_claim_level="diagnostic",rights_status="generated_metrics_only",
                calibration_claim_allowed=False,checks=checks)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
