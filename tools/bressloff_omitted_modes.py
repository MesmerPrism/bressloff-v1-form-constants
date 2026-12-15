"""Test one frozen-field quadratic form when the omitted spatial modes return."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft2, ifft2

from bressloff_angular_defect import digest, physical_local, spatial_lift
from bressloff_angular_rate import BIAS, MU, SHIFT
from bressloff_exchange import response
from bressloff_mode_transfer import ROOT, S_MAX


def tile_error(n, p, width, imaginary):
    """Sum translated Fourier tile norms using a product strip and Parseval."""
    if p <= n or p%2 == 0 or n%2 == 0 or width <= 0 or not 0 <= imaginary < np.pi/2:
        raise ValueError("invalid strip or tile")
    d = 2*np.exp(-width*((p+1)//2-n//2))/(-np.expm1(-width*p))
    return float(S_MAX/np.cos(imaginary)**2 * (2*d+d*d))


def lower_energy_contribution(high, first, err):
    if not (0 <= first <= high*(1+1e-12) and err >= 0):
        raise ValueError("inconsistent projection")
    return 1.633*max(0.,first-err)**2 - .634*(high+2*err)**2


def measure(field, vector, p):
    """High part of S v on a p-grid and its first angular harmonic component."""
    n, _, m = field.shape
    if n%2 == 0 or p%2 == 0 or p <= n or vector.shape != (n,n,m):
        raise ValueError("odd square Fourier bands required")
    k = np.arange(-(n//2),n//2+1) % p
    idx = np.ix_(k,k)
    cos, sin = np.zeros((2,p,p), complex)
    high = 0.
    for j in range(m):
        v = np.zeros((p,p), complex)
        v[idx] = vector[...,j]
        slope = response(spatial_lift(field[...,j], p), BIAS)[1]
        z = fft2(slope*ifft2(v, norm="forward",overwrite_x=True),norm="forward",overwrite_x=True)
        z[idx] = 0.
        high += np.vdot(z,z).real
        cos += np.cos(2*np.pi*j/m)*z
        sin += np.sin(2*np.pi*j/m)*z
        del z,v,slope
    return float(np.sqrt(high)), float(np.sqrt((np.vdot(cos,cos).real+np.vdot(sin,sin).real)*2/m))


def read(stem):
    return json.loads((ROOT/"reports"/f"bressloff-{stem}.json").read_bytes())


def assess(fields, vectors, n):
    src, = (r for r in read("mode-transfer")["rows"] if r["n"]==n)
    budget = read("rate-budget")
    rate, = (r for r in budget["rows"] if r["n"]==n)
    field = fields/f"m96-{n}.npy"
    vector = vectors/f"tight-{n}.npy"
    if (digest(field)!=src["field_sha256"] or rate["field_sha256"]!=src["field_sha256"]
            or digest(vector)!=rate["vector_sha256"] or budget["shift"]!=list(SHIFT)
            or budget["mu"]!=MU or budget["bias"]!=BIAS):
        raise ValueError("field, shift or vector mismatch")
    u,v = (np.load(p, allow_pickle=False) for p in (field,vector))
    if u.shape != (n,n,96) or not abs(np.linalg.norm(v)-1) < 1.e-12:
        raise ValueError("unverified norm or shape")
    p = 7*n
    high, first = measure(u,v,p)
    err = tile_error(n,p,src["min_strip_width"],src["max_imaginary_bound"])*(1+1.e-12)
    cost = lower_energy_contribution(high, first, err)
    upper = (abs(rate["rate"])+rate["transfer"]["total_radius"])*S_MAX*(1+1e-12)**2
    energy = upper-MU*cost
    return dict(n=n, p=p, field_sha256=digest(field), vector_sha256=digest(vector),
                high_norm_sampled=high, first_norm_sampled=first, alias_allowance=err,
                high_connectivity_lower=cost, retained_energy_upper=upper,
                restored_energy_upper=energy, negative_trial=bool(energy<0))


def run(fields,vectors):
    theta = 2*np.pi*np.arange(96)/96
    pair = np.stack((np.cos(theta),np.sin(theta)))*np.sqrt(2/96)
    lower = float(np.linalg.eigvalsh(physical_local(96)-1.633*pair.T@pair)[0])
    if not lower > -.634:
        raise ValueError("local matrix lower bound failed")
    rows = []
    for n in (279,243):
        rows.append(assess(fields,vectors,n))
        print(rows[-1],flush=True)
    return dict(format="bressloff-omitted-modes-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", rights_status="generated summary metrics only",
                implementation_status="frozen-field trial under restoration of spatial modes",
                public_claim_level="conditional form estimate for a fixed input",
                calibration_claim_allowed=False, stability_claim_allowed=False, m=96, mu=MU,
                bias=BIAS, shift=list(SHIFT), local_minus_projection_min=lower, rows=rows,
                scope="One trial per field, original 96-channel local matrix and continuous spatial and aperture integration.",
                limits=["The projected stationary field is held fixed and need not solve the extended system.",
                        "No equilibrium stability, spectral ordering or continuous orientation claim.",
                        "Uses floating-point estimates without directed rounding."])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fields",type=Path,required=True)
    cli.add_argument("--vectors",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    result = run(args.fields,args.vectors)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
