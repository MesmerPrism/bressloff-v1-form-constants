"""Look for a second stationary pattern on the shorter tripled domain."""
import argparse
import json
from pathlib import Path

from bressloff_competition import peaks, domain, em
import numpy as np
from scipy.fft import fft, ifft, rfft2, irfft2
from scipy.sparse.linalg import LinearOperator, eigsh, gmres


def coupling(c):
    local, diag = em.build(c)
    mu = c["critical_mu"]*(1+em.EPS)

    def apply(u):
        z = rfft2(u,axes=(0,1))*diag
        return mu*(u@local+irfft2(z,s=u.shape[:2],axes=(0,1)))
    return apply


def solve(kind, n):
    c = domain(kind,n,.95)
    apply = coupling(c)
    x,y = np.indices((c["n"],)*2)*2*np.pi/c["n"]
    u = np.zeros((*x.shape,c["m"]))
    for i,j in [(3,3),(3,1)]:
        symbol = em.symbol(kind,c["m"],*em.wave(c,i,j))
        v = np.linalg.eigh(symbol)[1][:,-1]
        u += .11*np.sqrt(c["m"])*np.cos(i*x+j*y)[...,None]*v

    solution, history = inversion_solve(u, apply)
    return c, solution, history


def inversion_solve(u, apply):
    """Pin spatial phases by inversion and check the unprojected equation."""
    def project(z):
        return .5*(z+np.roll(z[::-1,::-1],(1,1),axis=(0,1)))
    u = project(u)
    history = []
    for _ in range(12):
        rhs = apply(np.tanh(u))-u
        history.append(float(abs(rhs).max()))
        if history[-1]<5.e-12:
            return u,history
        slope = 1/np.cosh(u)**2

        def action(v):
            return v-project(apply(slope*project(v.reshape(u.shape)))).ravel()
        op = LinearOperator((u.size,u.size),matvec=action,dtype=float)
        d,code = gmres(op,project(rhs).ravel(),rtol=1.e-8,atol=1.e-13,restart=100,maxiter=12)
        if code:
            raise ArithmeticError(f"Unresolved Newton step {code}")
        u += project(d.reshape(u.shape))
    raise ArithmeticError(f"No convergence {history}")


def stability(c,u):
    apply = coupling(c)
    root = 1/np.cosh(u)

    def action(v):
        return (root*apply(root*v.reshape(u.shape))).ravel()-v
    cols = []
    for axis in (0,1):
        freq = np.fft.fftfreq(c["n"])*c["n"]
        k = freq[:,None,None] if axis==0 else freq[None,:,None]
        du = ifft(fft(u,axis=axis)*(1j*k),axis=axis).real
        cols.append((root*du).ravel())
    tr = np.linalg.qr(np.stack(cols,axis=1))[0]
    op = LinearOperator((u.size,u.size),matvec=action,dtype=float)
    values,vectors = eigsh(op,k=6,ncv=48,which="LA",tol=1.e-10,
                           v0=np.random.default_rng(42).standard_normal(u.size))
    shares = ((tr.T@vectors)**2).sum(axis=0)
    error = max(np.linalg.norm(action(v)-a*v) for a,v in zip(values,vectors.T))
    if error>1.e-9 or (shares>.99).sum()!=2:
        raise ArithmeticError(f"Unresolved spectrum {error}, {values}, {shares}")
    return dict(translations=values[shares>.99].tolist(),leading=float(max(values[shares<.5])),
                max_residual=float(error),rates=values[::-1].tolist(),translation_shares=shares[::-1].tolist())


def report():
    rows = []
    for kind in ("odd","even"):
        for n in (9,13):
            c,u,hist = solve(kind,n)
            waves = peaks(c,u)
            if {tuple(w["mode"]) for w in waves[:2]}!={(3,3),(3,1)}:
                raise ArithmeticError("Lost oblique solution")
            rates = stability(c,u)
            print(kind,n,hist[-1],rates["leading"],rates["translations"],flush=True)
            rows.append(dict(kind=kind,domain=c,period_factor=.95,peaks=waves,
                             residuals=hist,stability=rates,field=em.preview(u)))
    return dict(format="bressloff-oblique-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="exploratory oblique stationary solve",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated fields and metrics only", excess=em.EPS,trials=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    data = report()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
