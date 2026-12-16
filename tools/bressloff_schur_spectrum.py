"""Complete N15 physical Schur reduction in Fourier coordinates at two shifts."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample
from scipy.sparse.linalg import LinearOperator, cg

import bressloff_angular_correct as ac
from bressloff_angular_defect import physical_local
from bressloff_angular_rate import BIAS, MU, Q, SHIFT, make_diagonal
from bressloff_continuum import schedule
from bressloff_exchange import response
from bressloff_schur_action import (correct_field, exceptional_angular_basis, metrics,
                                   periodize_even, sha256, stationary_components)


class FourierOperator:
    """H = S(I − μ D S), stored in standard signed FFT order by spatial frequency."""

    def __init__(self, field, shift):
        n, width, m = field.shape
        if width != n or n not in (3,15,21) or m not in (48,96):
            raise ValueError("use N3, N15 or N21 with 48 or 96 orientations")
        if not np.isrealobj(field) or not np.isfinite(field).all():
            raise ValueError("invalid real field")
        if np.max(abs(periodize_even(field)-field)) > 1e-13:
            raise ValueError("requires inversion-even field")
        self.n, self.m, self.size = n, m, n*n
        self.field, self.shift = field, tuple(shift)
        self.order = int(schedule(Q,n)["nodes"])
        self.diagonal = make_diagonal(n,m,Q,shift,self.order).reshape(n*n,m)
        self.local = physical_local(m)
        self.basis = exceptional_angular_basis(m)
        p = 5*n
        lifted = resample(resample(field,p,axis=0),p,axis=1)
        slope = response(lifted,BIAS)[1]
        self.lower, self.upper = float(slope.min()),float(slope.max())
        phi = np.fft.fft2(slope,axes=(0,1),norm="forward")
        self.imaginary = float(np.max(abs(phi.imag)))
        if self.imaginary > 1e-13 or self.lower <= 0:
            raise ValueError("invalid slope for a real Fourier calculation")
        self.k = np.rint(np.fft.fftfreq(n)*n).astype(int)
        i,j = [x.ravel() for x in np.meshgrid(self.k,self.k,indexing="ij")]
        ix, iy = (i[:,None]-i)%p, (j[:,None]-j)%p
        self.blocks = np.ascontiguousarray(phi.real[ix,iy,:].transpose(2,0,1))

    def S(self,x):
        return (self.blocks @ x.T[...,None])[...,0].T

    def H(self,x):
        sx = self.S(x)
        return self.S(x - MU*(sx*self.diagonal + sx@self.local))

    def high(self,x):
        return x-(x@self.basis)@self.basis.T


def high_bound(op):
    """Lower bound on the complementary block for the sampled finite matrix."""
    a,b = op.lower,op.upper
    # local <= c I + delta P by an explicit shifted matrix eigenvalue check.
    delta = .33
    c = float(np.linalg.eigvalsh(op.local-delta*(op.basis@op.basis.T))[-1])
    leak = min(1., (b-a)/(2*a))
    upper = float(np.max(op.diagonal))
    margin = 1/b - MU*(c + delta*leak**2 + upper)
    if not margin > 0:
        raise ArithmeticError("complementary lower bound inconclusive")
    d_norm = float(np.linalg.norm(op.local,ord=2) + abs(op.diagonal).max())
    return dict(slope_range=[a,b], low_leakage=leak, local_bound=c, delta=delta,
                lateral_upper=upper, coercivity=a*a*margin, norm_bound=b+MU*b*b*d_norm)


def columns(op, progress=None):
    """Compute every reduced column and bound the combined inner-solve error."""
    size = 2*op.size
    width = op.size*op.m
    bound = high_bound(op)
    def mv(flat):
        z = flat.reshape(op.size,op.m)
        return op.high(op.H(op.high(z))).ravel()
    linear = LinearOperator((width,width),matvec=mv,dtype=float)
    matrix = np.empty((size,size))
    residuals = []
    for col in range(size):
        if progress and col % 15 == 0:
            progress(col)
        lifted = np.zeros((op.size,op.m))
        lifted[col//2] = op.basis[:,col%2]
        rhs = op.high(op.H(lifted))
        z,info = cg(linear,rhs.ravel(),rtol=1.e-11,atol=0.,maxiter=120)
        if info:
            raise ArithmeticError(f"CG failed at column {col}, info={info}")
        image = op.H(lifted-op.high(z.reshape(lifted.shape)))
        matrix[:,col] = (image@op.basis).ravel()
        residuals.append(float(np.linalg.norm(op.high(image))))
    error = float(np.linalg.norm(residuals)*bound["norm_bound"]/bound["coercivity"])
    asymmetry = float(np.linalg.norm(matrix-matrix.T))
    if not error < 1.e-8 or not asymmetry < 1.e-8:
        raise ArithmeticError("unresolved complementary solve or symmetry")
    return (matrix+matrix.T)/2, dict(**bound, max_residual=max(residuals),
                                     asymmetry=asymmetry,action_error=error)


def translation_plane(op):
    coeff = np.fft.fft2(op.field,axes=(0,1),norm="forward").real
    vectors = []
    for k in (op.k[:,None,None],op.k[None,:,None]):
        vectors.append(((k*coeff).reshape(op.size,op.m)@op.basis).ravel())
    pair = np.column_stack(vectors)
    if np.linalg.matrix_rank(pair) != 2:
        raise ValueError("rank-deficient translation pair")
    return np.linalg.qr(pair)[0]


def physical_check(operator):
    """Test H without cached convolution blocks on a complex physical probe."""
    from bressloff_angular_defect import retained_fft
    from scipy.signal import resample
    n,m = operator.n,operator.m
    p = 5*n
    rng = np.random.default_rng(515)
    shape = operator.field.shape
    probe = rng.standard_normal(shape) + 1j*rng.standard_normal(shape)
    def lift(x):
        return resample(resample(x,p,axis=0),p,axis=1)
    def fft(x):
        return np.fft.fft2(x,axes=(0,1),norm="forward")
    def inverse(x):
        return np.fft.ifft2(x,axes=(0,1),norm="forward")
    slopes = response(lift(operator.field),BIAS)[1]
    def slope_band(x):
        return inverse(retained_fft(slopes*lift(x),n))
    weighted = fft(slope_band(probe))
    diagonal = make_diagonal(n,m,Q,operator.shift,int(schedule(Q,n)["nodes"]))
    connectivity = inverse(diagonal * weighted + weighted @ physical_local(m))
    expected = slope_band(probe-MU*connectivity)
    actual = inverse(operator.H(fft(probe).reshape(n*n,m)).reshape(shape))
    relative = float(np.linalg.norm(expected-actual)/np.linalg.norm(expected))
    if not relative < 1e-11:
        raise ArithmeticError("physical-space and Fourier actions disagree")
    return relative


def evaluate(field,shift,progress):
    op = FourierOperator(field,shift)
    probe_error = physical_check(op)
    plane = translation_plane(op)
    matrix, bound = columns(op,progress)
    values,vectors = np.linalg.eigh(matrix)
    defect = float(np.linalg.norm(matrix@vectors - vectors*values))
    radius = bound["action_error"] + defect
    overlap = ((plane.T@vectors)**2).sum(axis=0)
    return dict(shift=list(shift), nodes=op.order, n=op.n, m=op.m, p=5*op.n,
                physical_relative_error=probe_error, imaginary_slope_max=op.imaginary,
                complementary_block=bound, diagonalization_residual=defect,
                estimated_error=radius, eigenvalues=values.tolist(),
                positive=int(np.sum(values>radius)), negative=int(np.sum(values < -radius)),
                unresolved=int(np.sum(abs(values)<=radius)),
                translation_overlap_squared_first_four=overlap[:4].tolist(),
                translation_residuals=np.linalg.norm(matrix@plane,axis=0).tolist())


def run(source,work,out):
    work.mkdir(parents=True,exist_ok=True)
    pause = work.parent/"PAUSE"
    status = work/"status.txt"
    def progress(label,index):
        if pause.exists():
            raise RuntimeError("pause requested")
        status.write_text(f"phase={label} columns={index}/450\n",encoding="utf-8")
    progress("correction",0)
    prior = Path(__file__).resolve().parents[1]/"reports/bressloff-schur-action.json"
    initial_hash = json.loads(prior.read_bytes())["correction"]["corrected_field_sha256"]
    if sha256(source) != initial_hash:
        raise ValueError("unmatched initial N15 field")
    initial = np.load(source,allow_pickle=False)
    if initial.shape != (15,15,96):
        raise ValueError("expected N15 M96")
    corrected,rows = correct_field(initial,status,pause,max_steps=100,factor=5)
    diagonal,local,order = stationary_components(15)
    defects = {str(f):metrics(ac.rhs(corrected,15,f*15,Q,MU,BIAS,diagonal,local))
               for f in (3,5,7)}
    if not np.any(corrected) or not all(defects[f]["max"] < 1e-12 for f in ("5","7")):
        raise ArithmeticError("correction did not pass both response grids")
    output = work/"corrected-n15-5n.npy"
    np.save(output,corrected,allow_pickle=False)
    sectors = {}
    for label,shift in (("zero",(0.,0.)),("weak",SHIFT)):
        sectors[label] = evaluate(corrected,shift,lambda i:progress(label,i))
    report = dict(format="bressloff-schur-spectrum-v1",
                  model_family="bressloff_orientation_hypercolumn",source_key="bressloff-2001",
                  implementation_status="complete physical Schur matrices at two finite shifts",
                  public_claim_level="conditional numerical diagnostic",
                  rights_status="generated summary metrics only", calibration_claim_allowed=False,
                  stability_claim_allowed=False, q=Q, mu=MU, bias=BIAS, aperture_nodes=order,
                  initial_sha256=initial_hash, correction_steps=len(rows)-1,
                  field=dict(path=output.name,shape=list(corrected.shape),sha256=sha256(output)),
                  stationary_max_and_rms=defects, sectors=sectors,
                  limits=["N15 M96, 5N slope, two shifts only. No spatial tail estimate here.",
                          "Schur form eigenvalues are not physical growth rates.",
                          "The error estimate omits roundoff, equilibrium error and continuum transfer."],
                  reproducible_cli="python tools/bressloff_schur_spectrum.py --corrected-source Figure38-120/schur_action/corrected-n15.npy --work replay/schur_spectrum --out replay/schur-spectrum.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    progress("complete",450)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--corrected-source",type=Path,required=True)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    run(args.corrected_source,args.work,args.out)
