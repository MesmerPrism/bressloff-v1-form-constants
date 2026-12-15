"""Separate angular-sector sampling from the response law in Rust Dynamics."""
import argparse
import json
from math import erf, log1p, pi, sqrt
from pathlib import Path

import bressloff_stencil as stencil
import numpy as np


def widths():
    # Match the iterative stopping rule in payload.rs.
    s = .064
    for _ in range(100):
        diff = .064-sqrt(2*s*log1p(s)/(s+2))
        if abs(diff)<1.e-7:
            break
        s += diff
    return s/(1+s), s


def dc_integral():
    a, b = widths()
    return sqrt(2*pi)*(erf(3.5*b/(sqrt(2)*a))-erf(3.5/sqrt(2)))


def continuous(m, modes, order=32):
    # In polar coordinates r dr dtheta removes the 1/r in the stencil.
    # Integrate both opposite wedges, retaining the original radial cutoff.
    a,b = widths()
    x,g = np.polynomial.legendre.leggauss(order)
    r = (x+1)*1.75*b
    w = g*1.75*b*(np.exp(-.5*(r/a)**2)/a-np.exp(-.5*(r/b)**2)/b)
    phi = (np.arange(m)[:,None]+.5*x)*pi/m
    rays = np.array([np.cos(phi),np.sin(phi)])
    result = []
    for i,j in modes:
        k = 2*pi*(i*rays[0]+j*rays[1])
        result.append((np.cos(k[...,None]*r)@w)@g)
    return np.array(result)


def balance(sampled, dc):
    # Change the zero-offset tap in each channel. Frequency differences stay fixed.
    return sampled-sampled[0]+dc


def analyze(local, lateral, beta, side):
    k = (local + beta*lateral[:,None,:]*np.eye(len(local))).reshape(side,side,*local.shape)
    mu, state, first = stencil.onset(k)
    eig = np.linalg.eigvalsh(k)[...,-1]
    return dict(critical_mu=mu, critical_mode=first["mode"], uniform_rate=first["uniform"],
                state_range=[float(state.min()),float(state.max())],
                unit_slope_centered_mu=float(1/eig.max()))


def report(exe):
    m, side = 12, 21
    f = np.rint(np.fft.fftfreq(side)*side).astype(int)
    modes = [(i,j) for i in f for j in f]
    reference = continuous(m, modes)
    alternate = continuous(m, modes, 48)
    change = float(abs(reference-alternate).max())
    if change > 1e-10:
        raise ArithmeticError("Unresolved polar quadrature")
    rows = []
    integral = None
    for n in [24,32,48,64]:
        spec = stencil.rust(exe,n,m)
        if spec["r0"] != .064 or spec["beta"] != 3. or spec["alpha"] != 1.:
            raise ValueError("Unexpected Dynamics defaults")
        local = np.array(spec["angular"]).reshape(m,m)/m
        np.fill_diagonal(local,0.)
        taps = np.zeros((n,n,m))
        for k, entries in enumerate(spec["offsets"]):
            for i,j,w in entries:
                taps[i,j,k] += w
        spectrum = np.fft.fft2(taps,axes=(0,1))
        if abs(spectrum.imag).max()>1e-12:
            raise ValueError("Unexpected asymmetric angular sector")
        sampled = np.array([spectrum[i,j].real for i,j in modes])
        balanced = balance(sampled,dc_integral())
        def summarize(values):
            return dict(rms_error=float(np.mean((values-reference)**2)**.5),
                        **analyze(local,values,spec["beta"],side))
        if integral is None:
            integral = summarize(reference)
        row = dict(n=n, sampled=summarize(sampled), balanced=summarize(balanced),
                   sector_constant_range=[float(sampled[0].min()),float(sampled[0].max())])
        rows.append(row)
        print(n,row["sampled"]["critical_mu"],row["balanced"]["critical_mu"],flush=True)
    return dict(format="bressloff-sampling-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2002",implementation_status="finite sector sampling controls",
                public_claim_level="numerical diagnostic",rights_status="generated summary metrics only",
                calibration_claim_allowed=False,m=m,max_component=side//2,widths=widths(),
                beta=3.,dc=dc_integral(),quadrature_max_abs=change,integral=integral,rows=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--exe",type=Path,default=stencil.DEFAULT)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.write_bytes((json.dumps(report(args.exe),indent=2,allow_nan=False)+"\n").encode())
