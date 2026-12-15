"""Spatial quadrature checks with a fixed set of 99 x 99 Fourier modes."""
import argparse
import json
from pathlib import Path
import tempfile

import bressloff_arc_mirror as mirror
from bressloff_arc_mirror import b, grid, st
import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.sparse.linalg import LinearOperator, gmres


NAMES = ("lower", "restart", "returned", "mirror", "direct")
GRIDS = (99, 150, 198, 297, 396)
OFFSET = np.pi/np.sqrt(3.)


def sources(folder=None):
    if folder is None:
        with tempfile.TemporaryDirectory() as work:
            st.study(None, Path(work))
            return sources(Path(work))
    states = mirror.inputs(folder, 99)
    states["direct"] = np.load(folder/"direct-99.npy",allow_pickle=False)
    path = folder/"mirror-returned-99.npy"
    states["mirror"] = np.load(path,allow_pickle=False) if path.exists() else mirror.mirror_state(states["returned"])
    refs = json.loads((b.ROOT/"reports/bressloff-arc-stability.json").read_bytes())
    target = {r["name"]:r for r in refs["rows"] if r["n"]==99}
    h = st.cell(99)
    for k in NAMES:
        u = states[k]
        obs = st.validate(u,99) if k=="direct" else st.shifted_observation(h,u,.10)
        if not (abs(obs["ratio"]-target[k]["ratio"])<1.e-9 and
                abs(obs["mode_rms"]-target[k]["mode_rms"])<1.e-9 and
                b.relative(b.even(u), u)<1.e-12):
            raise ValueError(f"Different source field for {k}")
    return states


def shift(u, angle):
    n = u.shape[1]
    phase = np.exp(1j*angle*np.rint(np.fft.fftfreq(n)*n))
    return np.fft.ifft(np.fft.fft(u,axis=1)*phase[None,:,None],axis=1).real


def sample(h, u, grids=GRIDS):
    final = Padded(h,grids[-1]).rhs(u)
    rows = []
    half, off = st.half_cell(u), shift(u,OFFSET)
    for p in grids:
        a = Padded(h,p)
        result = a.rhs(u)
        def maximum(v):
            return float(np.max(abs(v)))
        rows.append(dict(p=p, residual=maximum(result),
                         rms=float(np.sqrt(np.mean(result**2))),
                         rhs_change=maximum(result-final),
                         half_defect=maximum(a.rhs(half)-st.half_cell(result)),
                         off_grid_defect=maximum(a.rhs(off)-shift(result,OFFSET))))
    return rows


class Padded:
    """Only the sampling of the pointwise response changes. Keep the angular grid."""
    def __init__(self, h, p, excess=.10):
        if p < h.n or h.n%2 == 0:
            raise ValueError("Expected an odd retained grid and at least as many response samples")
        self.h, self.p = h, p
        self.excess = excess
        self.mu = h.c["critical_mu"]*(1+excess)
        self.r = h.n//2

    def spectrum(self, y):
        z = rfft2(y, axes=(0,1), norm="forward")
        r = self.r
        return np.concatenate([z[:r+1,:r+1], z[-r:,:r+1]])

    def values(self, z, p):
        if p != self.h.n:
            a = np.zeros((p,p//2+1,self.h.m), dtype=complex)
            r = self.r
            a[:r+1,:r+1] = z[:r+1]
            a[-r:,:r+1] = z[-r:]
            z = a
        return irfft2(z, s=(p,p), axes=(0,1), norm="forward")

    def lift(self, u):
        return self.values(self.spectrum(u), self.p)

    def project(self, v):
        return self.values(self.spectrum(v), self.h.n)

    def filtered(self, y):
        z = self.spectrum(y)
        return z@self.h.local + z*self.h.diag

    def kernel(self, y):
        return self.values(self.filtered(y), self.p)

    def native(self, y):
        return self.values(self.filtered(y), self.h.n)

    def rhs(self, u):
        response = b.response(self.lift(u), self.h.bias)[0]
        return self.mu*self.native(response)-u

    def derivative(self, v, slope):
        return self.mu*self.native(slope*self.lift(v))-v


def correction_observation(a, u):
    h = a.h
    x,y,z = h.waves.real@u.ravel()/u.size
    error = float(abs(a.rhs(u)).max())
    if not (error < 5.e-12 and y*z > 0 and b.relative(b.even(u), u)<1.e-10):
        raise ArithmeticError("Unresolved stationary equation, phase or inversion center")
    return dict(excess=float(a.excess), x=float(x), native_y=float((y+z)/2),
                y=float(abs(y+z)/2), ratio=float(2*x/abs(y+z)),
                residual=error, collocation_residual=b.residual(h,u,a.excess),
                mode_rms=b.mode_rms(u), mirror_relative_l2=b.mirror_error(u),
                yz_difference=float(abs(y-z)))


def correct(a, calc, u, limit=12, history=None):
    """Newton iteration on the retained field with the padded Jacobian."""
    if history is None:
        history = []
    for i in range(limit+1):
        y, slope = b.response(a.lift(u), a.h.bias)
        rhs = a.mu*a.native(y)-u
        err = float(np.max(abs(rhs)))
        history.append(err)
        print("Newton", a.p, i, err, flush=True)
        if err < 2.e-13:
            return u, history
        if i == limit or not np.isfinite(err):
            raise ArithmeticError("Stationary correction limit")

        def action(v):
            du = b.even(v.reshape(u.shape))
            return v-a.mu*a.native(slope*a.lift(du)).ravel()

        jac = LinearOperator((u.size,)*2, matvec=action, dtype=float)
        pre = calc.preconditioner(a.mu, slope)
        delta, status = gmres(jac, rhs.ravel(), M=pre, rtol=2.e-7, atol=1.e-12,
                              restart=130, maxiter=4)
        if status:
            raise ArithmeticError(f"Unresolved GMRES {status}")
        u = b.even(u+delta.reshape(u.shape))


def independent_rhs(a,u):
    """Separable SciPy resampling followed by the unmodified native operator."""
    y = b.interpolate(u, (a.p,a.p,a.h.m))
    f = b.response(y, a.h.bias)[0]
    return a.mu*a.h.apply(b.interpolate(f,u.shape))-u


def compare(u,obs,v,target):
    if obs["native_y"]*target["native_y"] < 0:
        u = st.half_cell(u)
    return grid.ep.compare(u,v,obs,target)


def observe(a, u):
    row = correction_observation(a,u)
    control = float(np.max(abs(independent_rhs(a,u))))
    if control >= 5.e-12:
        raise ArithmeticError("Independent residual check failed")
    return dict(field=row, independent_residual=control)


def match_inputs(folder, states):
    import bressloff_arc_turn99 as tn
    data = json.loads((b.ROOT/"reports/bressloff-arc-turn99.json").read_bytes())
    e = data["branch"][11]["excess"]
    if folder is not None and (folder/"turn-restart-11.npz").exists() and (folder/"return-match.npy").exists():
        w = np.load(folder/"turn-restart-11.npz",allow_pickle=False)["w"]
        second = np.load(folder/"return-match.npy",allow_pickle=False)
    else:
        solver = tn.Arc(b.Solver(st.cell(99)))
        w = tn.walk(solver,states["restart"],tn.RESTART)[-1][0]
        path = tn.walk(solver,states["returned"],tn.RETURN[:3])
        second = tn.match_gain(solver,path[2],path[3],e)
    first = w[:-1].reshape((99,99,48))*np.sqrt(99*99*48)
    for u,ref in [(first,data["branch"][11]),(second,data["return_field"])]:
        actual = st.shifted_observation(st.cell(99),u,e)
        if abs(actual["ratio"]-ref["ratio"])>1.e-9:
            raise ValueError("Wrong matched-gain field")
    return e,first,second


def calculate(states, matched, solve, sampler=sample):
    h = st.cell(99)
    fixed = {name:sampler(h,states[name],GRIDS) for name in NAMES}
    corrections = []
    roots = {}
    def run(name,n,p,u,e=.10):
        a = Padded(st.cell(n),p,e)
        v,history = solve(name,a,u)
        if abs(history[0]-np.max(abs(a.rhs(u))))>1.e-11:
            raise ArithmeticError("Inconsistent initial field")
        row = dict(n=n,p=p,solved=True,history=history,**observe(a,v))
        if abs(row["field"]["residual"]-history[-1])>1.e-13:
            raise ArithmeticError("Inconsistent final field")
        return v,row

    for name in NAMES:
        u = states[name]
        v,row = run(f"{name}-198",99,198,u)
        native = correction_observation(Padded(h,99),u)
        row.update(name=name, initial=native, change=compare(u,native,v,row["field"]))
        corrections.append(row)
        roots[name] = v,row["field"]
    base,base_obs = roots["restart"]
    for row in corrections:
        row["vs_restart"] = compare(*roots[row["name"]],base,base_obs)

    prev,obs = base,base_obs
    for p in (297,396):
        v,row = run(f"restart-{p}",99,p,prev)
        row.update(name="restart", change=compare(prev,obs,v,row["field"]))
        corrections.append(row)
        roots[p] = prev,obs = v,row["field"]

    cutoff = []
    resolutions = {99:roots[297]}
    for n in (85,117):
        pred = b.interpolate(roots[297][0],(n,n,48))
        v,row = run(f"cutoff-{n}",n,3*n,pred)
        resolutions[n] = v,row["field"]
        coarse,fine = (85,99) if n==85 else (99,117)
        row["change"] = compare(*resolutions[coarse], *resolutions[fine])
        cutoff.append(row)

    e,first,second = matched
    path = []
    u = base
    for i,level in enumerate((e,.099,.09875)):
        u,row = run(f"down-{i}",99,198,u,level)
        path.append(row)
        if i==0:
            center = u,row["field"]
    repeats = []
    for key,u in (("arc",first),("other",second)):
        v,row = run(f"{key}-0",99,198,u,e)
        row.update(name=key, vs_path=compare(v,row["field"],*center))
        repeats.append(row)
    return dict(format="bressloff-oversample-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="padded response quadrature and retained-mode Newton correction",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated summary metrics only", m=48, kind="even", bias=.01, kernel="finite",
                cell_degrees=120, n=99, excess=.10, offset=OFFSET, grids=list(GRIDS), fixed=fixed,
                corrections=corrections, cutoff=cutoff, path=path, repeats=repeats,
                references=["bressloff-arc-stability-v1","bressloff-arc-turn99-v1"])


def study(folder=None, save=None):
    states = sources(folder)
    matched = match_inputs(folder,states)
    solvers = {}
    def solve(key,a,u):
        if a.h.n not in solvers:
            solvers[a.h.n] = b.Solver(a.h)
        v,history = correct(a,solvers[a.h.n],u)
        st.save_field(save,key,v)
        return v,history
    return calculate(states,matched,solve)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--states",type=Path)
    cli.add_argument("--save",type=Path)
    args=cli.parse_args()
    st.arc.write(args.out, study(args.states,args.save))
