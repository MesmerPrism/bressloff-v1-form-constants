"""Cross-language checks of the new spectral and original finite Dynamics solvers."""
import argparse
import json
from pathlib import Path
import subprocess

import bressloff_emergence as em
import bressloff_stencil as stencil
import numpy as np


def rms(u):
    return float(np.mean((u-u.mean(axis=(0, 1)))**2)**.5)


def errors(ref, candidate):
    if ref.shape != candidate.shape or not np.isfinite(candidate).all() or not np.isfinite(ref).all():
        raise ValueError("Invalid field comparison")
    delta = ref-candidate
    return dict(relative_l2=float(np.linalg.norm(delta)/max(1e-30, np.linalg.norm(ref))),
                max_abs=float(np.max(abs(delta))), python_rms=rms(ref), rust_rms=rms(candidate))


def integrate(c, initial, excess, steps, dt):
    u = initial[None].copy()
    kernel = em.build(c)
    mu = c["critical_mu"]*(1+excess)
    for _ in range(steps):
        u = em.step(u, kernel, mu, dt, c["bias"])
    return u[0]


def trial(exe, c, seed, excess, end, dt, arm):
    u = em.initial(c, [seed])[0]
    params = {name: c[name] for name in ("kind","angle","cells","n","m","bias")}
    params.update(q=c["critical_q"]*c["scale"], mu=c["critical_mu"]*(1+excess),
                  steps=round(end/dt), dt=dt)
    req = dict(config=params, initial=u.ravel().tolist())
    raw = subprocess.run([str(exe),"bressloff-spectral"], input=json.dumps(req), text=True,
                         check=True, stdout=subprocess.PIPE).stdout
    candidate = np.array(json.loads(raw)).reshape(u.shape)
    ref = integrate(c, u, excess, params["steps"], dt)
    result = errors(ref, candidate)
    print(arm, c["kind"], c["angle"], result["relative_l2"], flush=True)
    return dict(test=arm, domain=c, seed=seed, end=end, dt=dt, excess=excess, **result,
                python=em.preview(ref), rust=em.preview(candidate))


def legacy(exe, n, m):
    # The existing local + sector connections diagonalize spatially on the torus.
    # This independent time integration uses those exported discrete weights.
    spec = stencil.rust(exe, n, m)
    blocks = stencil.blocks(spec)
    mu = 5.
    req = dict(center=[0.]*m, mu=mu, seed=11, amplitude=.05, dt=.08, steps=48)
    data = stencil.rust(exe, n, m, req)
    def rhs(v):
        z = np.fft.fft2(stencil.sigmoid(v)[0], axes=(0, 1))
        out = np.einsum("xyij,xyj->xyi", blocks, z)
        return mu*np.fft.ifft2(out, axes=(0, 1)).real-spec["alpha"]*v
    u, end = [np.reshape(data[k],(n,n,m)) for k in ("initial","final")]
    h = req["dt"]
    for _ in range(req["steps"]):
        a = rhs(u)
        b = rhs(u+h*a/2)
        d = rhs(u+h*b/2)
        e = rhs(u+h*d)
        u = u+h*(a+2*b+2*d+e)/6
    row = errors(u,end)
    row["centered_relative_l2"] = errors(u-u.mean(axis=(0,1)),end-end.mean(axis=(0,1)))["relative_l2"]
    return dict(n=n, m=m, mu=mu, dt=h, steps=req["steps"], **row)


def report(exe):
    rows = []
    for kind in em.KINDS:
        for angle in em.ANGLES:
            c = em.setup(kind, angle)
            rows.append(trial(exe, c, 11, em.EPS, 1800, 1., "primary"))
        for label, kwargs, excess, end, dt in [
            ("below", {}, -em.EPS, 400, 1.),
            ("space", dict(n=13), em.EPS, 1800, 1.),
            ("bias", dict(bias=.12), em.EPS, 1800, 1.),
            ("time", {}, em.EPS, 1800, .5),
            ("tripled", dict(cells=3), em.EPS, 1800, 1.),
        ]:
            rows.append(trial(exe, em.setup(kind,120,**kwargs), 23, excess, end, dt, label))
        if kind != "bulk":
            rows.append(trial(exe, em.setup(kind,120,m=48), 23, em.EPS, 1800, 1., "angles"))
    controls = [legacy(exe,n,m) for n,m in [(24,12),(32,12),(32,24),(48,12)]]
    if max(r["relative_l2"] for r in rows+controls) > 1e-7:
        raise ArithmeticError("Disagreement between integrators")
    return dict(format="bressloff-bridge-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="matched numerical operators",
                public_claim_level="cross-implementation diagnostic", calibration_claim_allowed=False,
                rights_status="generated fields and metrics only", trials=rows, finite_controls=controls)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--exe",type=Path,default=stencil.DEFAULT)
    args = cli.parse_args()
    result = report(args.exe)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
