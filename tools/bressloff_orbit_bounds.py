"""Adaptive translation bounds for a finite set of Figure 38 branch pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft2, fftshift, ifft2
from bressloff_angular_defect import digest
from bressloff_orbit_distance import symmetries

ROOT = Path(__file__).resolve().parents[1]
OFFSETS = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])


def cross(a,b,action):
    """Evaluate the cross spectrum by gathering the inverse lattice action."""
    n,_,m = a.shape
    k = np.arange(n)-n//2
    ij = np.stack(np.meshgrid(k,k,indexing="ij"),axis=-1)
    matrix = np.asarray(action["matrix"])
    inverse = np.rint(np.linalg.inv(matrix)).astype(int)
    if not np.array_equal(inverse@matrix,np.eye(2)):
        raise ValueError("non-lattice symmetry")
    source = ij@inverse.T
    valid = (np.abs(source)<=n//2).all(axis=-1)
    i,j = (source[valid]+n//2).T
    out = np.zeros((n,n),complex)
    out[valid] = np.mean(a[valid].conj()*b[i,j][:,action["axes"]],axis=1)
    return out


def evaluate(c,k,points):
    """Evaluate the real correlation at off-grid translations in small batches."""
    values = np.empty(len(points))
    for start in range(0,len(points),512):
        sl = slice(start,start+512)
        x,y = points[sl].T
        a = np.exp(1j*x[:,None]*k)
        b = np.exp(1j*y[:,None]*k)
        values[sl] = np.sum((a@c)*b,axis=1).real
    return values


def bound(c,grid=128,depth=13):
    """Bracket the largest correlation using zero gradient at any torus maximum."""
    n = len(c)
    if (c.shape!=(n,n) or n%2==0 or grid<n or depth<0 or not np.isfinite(c).all()):
        raise ValueError("invalid trigonometric polynomial or grid")
    k = np.arange(n)-n//2
    absolute = np.abs(c)
    norm = float(absolute.sum())
    curvature = float(np.sum(absolute*(abs(k[:,None])+abs(k[None,:]))**2))
    if curvature==0:
        value = float(c[n//2,n//2].real)
        return dict(lower=value,upper=value,survivors=grid**2,level=0)
    # Floating point slack for sample evaluation, not a directed-rounding bound.
    slack = 512*np.finfo(float).eps*norm
    h = np.pi/grid
    matrix = np.zeros((grid,grid),complex)
    matrix[np.ix_(k%grid,k%grid)] = c
    values = ifft2(matrix,norm="forward").real.ravel()
    centers = np.indices((grid,grid)).reshape(2,-1).T*(2*h)
    lo,hi = -np.inf,norm+slack
    for level in range(depth+1):
        lo = max(lo,float(values.max())-slack)
        ceiling = values+.5*curvature*h*h+slack
        hi = min(hi,float(ceiling.max()))
        active = centers[ceiling>=lo]
        if not len(active) or lo>hi:
            raise ArithmeticError("lost all maximizers")
        if level==depth or hi-lo<=4*slack or len(active)>65536:
            break
        h *= .5
        centers = (active[:,None,:]+h*OFFSETS).reshape(-1,2)
        values = evaluate(c,k,centers)
    return dict(lower=lo,upper=hi,survivors=len(active),level=level)


def distances(reference,candidate,grid=128,depth=13):
    if (reference.shape!=candidate.shape or reference.ndim!=3
            or reference.shape[0]!=reference.shape[1] or reference.shape[0]%2==0
            or not np.isrealobj(reference) or not np.isrealobj(candidate)
            or not np.isfinite(reference).all() or not np.isfinite(candidate).all()):
        raise ValueError("expected matched finite real odd square fields")
    ref = float(np.mean(reference**2))
    total = ref+float(np.mean(candidate**2))
    if ref<=0:
        raise ValueError("zero reference")
    def coeff(u):
        return fftshift(fft2(u,axes=(0,1),norm="forward"),axes=(0,1))
    a,b = coeff(reference),coeff(candidate)
    estimates = []
    for action in symmetries(a.shape[2]):
        item = bound(cross(a,b,action),grid,depth)
        estimates.append(dict(turn=action["turn"],handed=action["handed"],**item))
    # Keep both original norms even when rotation moves coefficients out of band.
    def distance(key):
        corr = max(r[key] for r in estimates)
        return float(np.sqrt(max(0.,total-2*corr)/ref))
    return dict(lower=distance("upper"),upper=distance("lower"),correlations=estimates)


def measure(directory,record,n):
    point = record[f"n{n}"]
    if not all(point["guards"].values()):
        raise ValueError("failed branch guards")
    fields,hashes = [],{}
    for key in ("positive","switched"):
        info = point["fields"][key]
        path = directory/info["path"]
        if path.name!=info["path"] or digest(path)!=info["sha256"]:
            raise ValueError("unmatched saved field")
        hashes[key] = info["sha256"]
        u = np.load(path,allow_pickle=False)
        if u.shape!=(n,n,48) or u.dtype!=np.float64:
            raise ValueError("wrong field layout")
        fields.append(u)
    refined = distances(*fields)
    old = point["orbit_distance_1024"]
    if (refined["upper"]<old["global_lower"]-1e-12 or refined["lower"]>old["global_upper"]+1e-12):
        raise ArithmeticError("new and original brackets disagree")
    return dict(n=n,gain=record["gain"],hashes=hashes,**refined)


def run(directory):
    source = json.loads((ROOT/"reports/bressloff-branch-minimum.json").read_bytes())
    records = sorted(source["rows"]+source["refinement"]["rows"],key=lambda r:r["gain"])
    rows = []
    for n in (37,45):
        samples = [measure(directory,r,n) for r in records]
        best = min(samples,key=lambda r:r["upper"])
        others = min(r["lower"] for r in samples if r is not best)
        rows.append(dict(n=n,best_gain=best["gain"],best_interval=[best["lower"],best["upper"]],
                         margin_to_other_samples=others-best["upper"],samples=samples))
    return dict(format="bressloff-orbit-bounds-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",implementation_status="adaptive torus translation bounds",
                rights_status="generated summary metrics only",public_claim_level="finite-grid diagnostic",
                calibration_claim_allowed=False,reference="positive field RMS",m=48,grid=128,depth=13,rows=rows,
                limits=["Only sampled gains and stored fields.", "Floating point without directed rounding.",
                        "Translation uncertainty excludes error in either stationary field."],
                reproducible_cli="python tools/bressloff_orbit_bounds.py --fields Figure38-118/branch_minimum --out replay/orbit-bounds.json")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fields",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    report = run(args.fields)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
