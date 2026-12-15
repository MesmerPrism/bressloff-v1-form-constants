"""Full-field test of the competing 40.9 degree branch on two sampling grids."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from bressloff_period import domain, em, match, SEEDS
from bressloff_oblique import inversion_solve
import numpy as np
from scipy.fft import fft2, ifft2, rfft2, irfft2


TIMES = (1800,6000,12000,24000,36000)
BASIS = np.array([[3,3],[3,1]])
GRIDS = (19,25)
REPORTS = Path(__file__).resolve().parents[1]/"reports"


def frames():
    """The six unoriented copies of this pair under the lattice symmetries."""
    rot = np.array([[1,-1],[1,0]])
    for handed in (1,-1):
        m = np.eye(2,dtype=int) if handed==1 else np.array([[1,-1],[0,-1]])
        for turn in range(3):
            yield BASIS@m.T, (handed*(np.arange(24)-8*turn))%24
            m = rot@m


def stationary(kind,n):
    """Solve on independent wave phases, so translation has no discrete ambiguity."""
    if n%2==0 or n<9:
        raise ValueError("Use odd phase grids")
    c = domain(kind,13,.95)
    def wave(i,j):
        return em.wave(c, *(np.array([i,j])@BASIS))
    diag = np.array([[em.lateral(kind,24,*wave(i,j)) for j in range(n//2+1)]
                     for i in np.rint(np.fft.fftfreq(n)*n)])
    mu = c["critical_mu"]*(1+em.EPS)
    local = em.local(24)

    def apply(u):
        z = rfft2(u,axes=(0,1))*diag
        return mu*(u@local+irfft2(z,s=(n,n),axes=(0,1)))
    u = np.zeros((n,n,24))
    for k,x in enumerate(np.indices((n,n))*2*np.pi/n):
        v = np.linalg.eigh(em.symbol(kind,24,*em.wave(c,*BASIS[k])))[1][:,-1]
        u += .11*np.sqrt(24)*np.cos(x)[...,None]*v
    result,history = inversion_solve(u,apply)
    z = fft2(result,axes=(0,1))/n**2
    if min(np.linalg.norm(z[1,0]),np.linalg.norm(z[0,1]))<.15:
        raise ArithmeticError("Lost a fundamental wave")
    return result,history[-1]


def evaluate(reference,n,modes,axes,phases):
    """Sample all Fourier harmonics at the transformed physical grid points."""
    p = reference.shape[0]
    h = fft2(reference,axes=(0,1))/p**2
    k = np.rint(np.fft.fftfreq(p)*p).astype(int)
    i,j = np.meshgrid(k,k,indexing="ij")
    a,b = modes.T@np.stack([i.ravel(),j.ravel()])
    h *= np.exp(1j*(i*phases[0]+j*phases[1]))[...,None]
    # Several harmonics can alias to one bin on the simulation grid.
    z = np.zeros((n,n,24),complex)
    np.add.at(z,(a%n,b%n),h.reshape(-1,24)[:,axes])
    return ifft2(z,axes=(0,1)).real*n**2


def align(u,coarse,fine):
    n = u.shape[0]
    z = fft2(u,axes=(0,1))/n**2
    h = fft2(fine,axes=(0,1))/fine.shape[0]**2
    def support(frame):
        modes,axes = frame
        return sum(np.linalg.norm(z[i,j])**2 for i,j in modes)
    modes,axes = max(frames(),key=support)
    dots = [np.vdot(v[axes],z[i,j]) for (i,j),v in zip(modes,[h[1,0],h[0,1]])]
    if min(abs(a) for a in dots)<1.e-12:
        raise ValueError("Need both oblique waves")
    phases = np.angle(dots)
    ref = evaluate(fine,n,modes,axes,phases)
    old = evaluate(coarse,n,modes,axes,phases)
    difference = u-ref
    # Hold out all Fourier bins except the two used to infer translation.
    held = z.copy()
    residual = fft2(difference,axes=(0,1))/n**2
    for i,j in modes:
        held[i,j] = held[-i,-j] = 0.
        residual[i,j] = residual[-i,-j] = 0.
    metrics = dict(modes=modes.tolist(),phases_rad=phases.tolist(),
                   relative_l2=match.relative(difference,u), max_abs=float(abs(difference).max()),
                   reference_delta=match.relative(old-ref,ref),
                   other_bins_l2=match.relative(residual,held) if np.linalg.norm(held)>1.e-12 else None)
    return metrics,ref


def integrate(c,kernel,mu):
    u = em.initial(c,SEEDS)
    for t in range(1,TIMES[-1]+1):
        u = em.step(u,kernel,mu,1.,0.)
        if t in TIMES:
            yield t,u


def trial(settings,trajectory=integrate):
    kind,n = settings
    c = domain(kind,n,.95)
    refs,errors = zip(*(stationary(kind,s) for s in GRIDS))
    k = em.build(c)
    mu = c["critical_mu"]*(1+em.EPS)
    runs = [dict(seed=seed,trace=[]) for seed in SEEDS]
    checks = 0
    for t,u in trajectory(c,k,mu):
        for state,r in zip(u,runs,strict=True):
            metrics,ref = align(state,*refs)
            r["trace"].append(dict(time=t,field_rhs=match.residual(state,k,mu),
                                   target_rhs=match.residual(ref,k,mu),**metrics))
            if t==12000 or (n==13 and t==36000):
                name = "period" if t==12000 else "competition"
                data = json.loads((REPORTS/f"bressloff-{name}.json").read_bytes())
                row = next(a for a in data["trials"] if a["domain"]==c)
                saved = next(s for s in row["runs"] if s["seed"]==r["seed"])
                if (em.preview(state)["xy_i8"]!=saved["field"]["xy_i8"] or
                        not np.isclose(r["trace"][-1]["field_rhs"], saved["trace"][-1]["field_rhs"],
                                       atol=1.e-12,rtol=1.e-6)):
                    raise ValueError("Archived field mismatch")
                checks += 1
            if t==36000:
                r.update(field=em.preview(state),target=em.preview(ref))
    if any([p["time"] for p in r["trace"]]!=list(TIMES) for r in runs):
        raise ValueError("Missing or repeated checkpoints")
    return dict(kind=kind,domain=c,mu=mu,stationary_residuals=errors,matched=checks,runs=runs)


def report(trials):
    if sum(t["matched"] for t in trials)!=12:
        raise ValueError("Incomplete comparison")
    return dict(format="bressloff-alignment-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",implementation_status="aligned oblique full-field comparison",
                public_claim_level="conditional numerical diagnostic",calibration_claim_allowed=False,
                rights_status="generated fields and metrics only",excess=em.EPS,dt=1.,
                phase_grids=GRIDS,period_factor=.95,trials=trials)


CASES = [(kind,n) for n in (13,9) for kind in ("odd","even")]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--jobs",type=int,choices=(1,2,3,4),default=1)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        data = report(list(pool.map(trial,CASES)))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
