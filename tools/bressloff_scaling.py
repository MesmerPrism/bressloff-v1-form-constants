"""Compare Figure 38 roll crossings with the cubic prediction as logistic bias shrinks."""
import argparse
import json
from pathlib import Path

from bressloff_exchange import Roll,brentq,np,response,LinearOperator,gmres
from scipy.linalg import eigvalsh


BIASES=(.01,.005,.0025,.00125,.000625)
CASES=(("even","finite"),("even","wrapped"),("bulk","finite"))
GRIDS=((17,24),(33,48))
WIDTH=.0002


class RefinedRoll(Roll):
    """Keep the original solve and polish in the centered subspace at small amplitudes."""
    def solve(self,gain,bias,amplitude):
        z,slope,residual=super().solve(gain,bias,amplitude)
        if residual<=5.e-15*abs(z).max():
            return z,slope,residual

        def center(u):
            return .5*(u+np.roll(u[::-1],1,axis=0))

        def action(v):
            return v-gain*self.apply(slope*center(v.reshape(z.shape))).ravel()

        error=gain*self.apply(response(z,bias)[0])-z
        mat=LinearOperator((z.size,)*2,matvec=action,dtype=float)
        step,flag=gmres(mat,error.ravel(),atol=1.e-19,rtol=1.e-6,restart=80,maxiter=4)
        if flag:
            raise ArithmeticError("Unresolved stationary refinement")
        z=center(z+step.reshape(z.shape))
        f,slope=response(z,bias)
        residual=float(abs(gain*self.apply(f)-z).max())
        if not residual<=5.e-15*abs(z).max():
            raise ArithmeticError("Insufficient relative stationary precision")
        return z,slope,residual


def dense(roll,bias,excess):
    """Rebuild the j=1 sector in physical roll coordinates, without iterative deflation."""
    n,m=roll.n,roll.m
    gain=roll.c["critical_mu"]*(1+excess)
    _,slope,_=roll.solve(gain,bias,np.sqrt(excess/roll.a))
    kernel=np.fft.ifft(roll.diag[1],axis=0)
    op=np.kron(np.eye(n),roll.local).astype(complex)
    i,j=np.arange(n),np.arange(m)
    op.reshape(n,m,n,m)[i[:,None,None],j,i[None,:,None],j]+=kernel[(i[:,None]-i)%n]
    s=np.sqrt(slope.ravel())
    mat=gain*s[:,None]*op*s
    values=eigvalsh(mat,subset_by_index=[n*m-2,n*m-1])
    return (values[::-1]-1).tolist()


def measure(roll,bias):
    if not bias>0:
        raise ValueError("Bias must be positive")
    a=roll.a+roll.coeff["self_bias_squared"]*bias**2
    d=roll.d+roll.coeff["gap_bias_squared"]*bias**2
    eta=2*bias*roll.triple
    if not (a>0 and d and eta>0):
        raise ValueError("Degenerate cubic crossing")
    cubic=a*(eta/d)**2
    scalar=roll.c["kind"]=="bulk"
    key="transverse_rate" if scalar else "paired_rate"
    def rate(ratio):
        return roll.evaluate(bias,ratio*cubic)[key]
    # Scale the search to avoid a fixed absolute tolerance near onset.
    ratio=brentq(rate,.1,1.35,xtol=1.e-9)
    z=roll.evaluate(bias,ratio*cubic)
    z.update(a=float(a),d=float(d),eta=float(eta),cubic_excess=float(cubic),
             branch="leading" if scalar else "paired",ratio=float(ratio),
             left_rate=rate(ratio*(1-WIDTH)),right_rate=rate(ratio*(1+WIDTH)),
             amplitude_ratio=float(z["amplitude"]/np.sqrt(z["excess"]/a)))
    if roll.n==17:
        z["dense_pairs"]=[dense(roll,bias,z["excess"]*scale) for scale in (1-WIDTH,1.,1+WIDTH)]
    return z


def run(work):
    rows=[]
    for n,m in GRIDS:
        for kind,kernel in CASES:
            roll=RefinedRoll(kind,n,m,kernel)
            for i,bias in enumerate(BIASES):
                row=measure(roll,bias)
                print(kind,kernel,n,bias,row["ratio"],row["left_rate"],row["right_rate"],flush=True)
                if work:
                    write(work/f"{n}-{kind}-{kernel}-{i}.json",row)
                rows.append(row)
    return rows


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())


def cases():
    for n,m in GRIDS:
        for kind,kernel in CASES:
            for i,bias in enumerate(BIASES):
                yield n,1 if kind=="bulk" else m,kind,kernel,bias,f"{n}-{kind}-{kernel}-{i}.json"


def assemble(rows):
    pairs={}
    drift=[]
    dense_errors=[]
    for z,(n,m,kind,kernel,bias,_) in zip(rows,cases(),strict=True):
        scalar=kind=="bulk"
        branch="leading" if scalar else "paired"
        rate=z["transverse_rate" if scalar else "paired_rate"]
        companion=z["paired_rate" if scalar else "transverse_rate"]
        direction=-1 if scalar else 1
        a,d,eta=z["a"],z["d"],z["eta"]
        if not (a>0 and -direction*d>0 and eta>0 and z["excess"]>0):
            raise ValueError("Invalid cubic coefficients or excess")
        cubic=a*(eta/d)**2
        amplitude_ratio=z["amplitude"]/np.sqrt(z["excess"]/a)
        if not ((n,m,kind,kernel,bias,branch)==tuple(z[k] for k in ("n","m","kind","kernel","bias","branch"))
                and abs(z["cubic_excess"]/cubic-1)<1.e-12
                and abs(z["ratio"]-z["excess"]/cubic)<1.e-12
                and .1<z["ratio"]<1.35 and .95<amplitude_ratio<1.05
                and abs(z["amplitude_ratio"]-amplitude_ratio)<1.e-12
                and 0<=z["residual"]<5.e-14 and abs(z["translation_rate"])<1.e-10
                and 0<=z["translation_residual"]<1.e-8 and z["other_rate"]<0
                and abs(rate)<1.e-12 and direction*companion>1.e-9
                and min(-direction*z["left_rate"],direction*z["right_rate"])>max(1.e-12,100*abs(rate))):
            raise ValueError(f"Unresolved crossing at {kind} {kernel} {n} {bias}")
        if n==17:
            left,center,right=z["dense_pairs"]
            k=0 if scalar else 1
            err=max(abs(left[k]-z["left_rate"]),abs(right[k]-z["right_rate"]),
                    abs(center[0]-z["transverse_rate"]),abs(center[1]-z["paired_rate"]))
            if not (err<1.e-13 and direction*left[k]<0<direction*right[k]):
                raise ValueError("Inconsistent dense sector")
            dense_errors.append(err)
        else:
            drift.append(abs(z["ratio"]-pairs[kind,kernel,bias]))
        pairs[kind,kernel,bias]=z["ratio"]
    summary=dict(max_grid_ratio_difference=max(drift),max_dense_difference=max(dense_errors),
                 max_stationary_residual=max(z["residual"] for z in rows),
                 max_translation_residual=max(z["translation_residual"] for z in rows),
                 max_crossing_rate=max(abs(z["paired_rate" if z["branch"]=="paired" else "transverse_rate"]) for z in rows),
                 min_bracket_rate=min(min(abs(z["left_rate"]),abs(z["right_rate"])) for z in rows),
                 max_amplitude_ratio_error=max(abs(z["amplitude_ratio"]-1) for z in rows))
    return dict(format="bressloff-scaling-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="full logistic roll and cubic threshold comparison",
                public_claim_level="sampled one-cell small-bias scaling diagnostic",
                rights_status="generated summary metrics only",calibration_claim_allowed=False,
                bias="tanh(gamma*zeta/2)",excess="mu / mu_c - 1",time="decay time units",
                domain="one 120-degree periodic cell, bulk is scalar p=0 truncation",
                cubic_excess="a*(eta/d)^2",ratio="excess / cubic_excess",
                amplitude_ratio="amplitude / sqrt(excess / a)",
                relative_bracket_half_width=WIDTH,summary=summary,rows=rows)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--work",type=Path)
    cli.add_argument("--assemble",action="store_true")
    args=cli.parse_args()
    if args.assemble:
        if not args.work:
            cli.error("--assemble requires --work")
        rows=[json.loads((args.work/name).read_bytes()) for *_,name in cases()]
    else:
        rows=run(args.work)
    result=assemble(rows)
    write(args.out,result)
    print(result["summary"])


if __name__=="__main__":
    main()
