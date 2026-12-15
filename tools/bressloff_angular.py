"""Vary angular and spatial resolution independently for the Rust Dynamics gain."""
import argparse
import json
from pathlib import Path

import bressloff_sampling as grid
from bressloff_stencil import DEFAULT, blocks, equilibrium, linear, onset, rust
import numpy as np
from scipy.optimize import brentq


WIDTHS = (24, 32, 48, 64)
CHANNELS = (8, 12, 16, 24)
SIDE = 21


def uniform(local, values, beta, side):
    """Exact maximum over the positive angular-uniform logistic equilibrium."""
    m = len(local)
    k = (local+beta*values[:, None, :]*np.eye(m)).reshape(side, side, m, m)
    sums = k[0, 0].sum(axis=1)
    a = float(sums.mean())
    if a <= 0 or np.ptp(sums) > 1.e-12:
        raise ValueError("Need a common positive row sum at zero frequency")
    eig = np.linalg.eigvalsh(k)[..., -1]
    top = float(eig.max())
    # u = mu*a*S(u). Thus mu*S'(u) = 2*u/(a*(1+exp(2*u))).
    # The unique maximum is interior, well below clipping at u=4.
    peak = brentq(lambda u: 2*u-1-np.exp(-2*u), 0., 1.)

    def rate(u):
        return 2*u*top/(a*(1+np.exp(2*u)))-1.

    maximum = float(rate(peak))
    state = mu = None
    if maximum >= 0:
        state = brentq(rate, 0., peak)
        mu = float(state*(1+np.exp(-2*state))/a)
    return dict(critical_mu=mu, state=state, maximum_rate=maximum,
                maximizing_mu=float(peak*(1+np.exp(-2*peak))/a),
                row_sum=a, largest_eigenvalue=top, unit_slope_centered_mu=1/top)


def sweep(exe, m):
    freq = np.rint(np.fft.fftfreq(SIDE)*SIDE).astype(int)
    modes = [(i, j) for i in freq for j in freq]
    ref = grid.continuous(m, modes)
    delta = float(abs(ref-grid.continuous(m, modes, 48)).max())
    if delta > 1.e-10:
        raise ArithmeticError("Unresolved polar quadrature")
    rows = []
    for n in WIDTHS:
        spec = rust(exe, n, m)
        beta = spec["beta"]
        if (spec["n"], spec["m"], spec["alpha"], spec["r0"], beta) != (n, m, 1., .064, 3.):
            raise ValueError("Unexpected Dynamics defaults")
        # Angular self-coupling is skipped by Dynamics. The block diagonal
        # therefore consists entirely of spatial Fourier multipliers.
        full = blocks(spec)
        if abs(full.imag).max() > 1.e-12:
            raise ValueError("Expected centrosymmetric offsets")
        local = np.array(spec["angular"]).reshape(m, m)/m
        if not np.allclose(local.diagonal(), 1/m, atol=1.e-14, rtol=0.):
            raise ValueError("Unexpected local self-weight")
        np.fill_diagonal(local, 0.)
        if not rows:
            baseline = local
            integral = uniform(local, ref, beta, SIDE)
            # Keep the effective angular self-term subtraction fixed at 1/12.
            fixed = uniform(local+(1/m-1/12)*np.eye(m), ref, beta, SIDE)
            reference = dict(m=m, quadrature_max_abs=delta, integral=integral,
                             fixed_subtraction=fixed)
        elif not np.array_equal(local, baseline):
            raise ValueError("Local weights changed with spatial resolution")
        samples = np.array([full[i, j].real.diagonal()/beta for i, j in modes])
        corrected = grid.balance(samples, grid.dc_integral())
        sampled = grid.analyze(local, samples, beta, SIDE)
        # Check for faster modes outside the common window at this gain.
        center = np.zeros(m)
        mu = sampled["critical_mu"]
        for gain in np.arange(.25, mu, .25):
            center = equilibrium(full, gain, center)
        center = equilibrium(full, mu, center)
        if not np.allclose([center.min(), center.max()], sampled["state_range"], atol=1.e-9, rtol=0.):
            raise ArithmeticError("Equilibrium branch mismatch")
        check = linear(full, mu, center)
        # Independently search all frequencies, including the Nyquist boundary.
        threshold, _, first = onset(full.real.copy())
        balanced = uniform(local, corrected, beta, SIDE)
        for result, values in ((sampled, samples), (balanced, corrected)):
            result["rms_error"] = float(np.sqrt(np.mean((values-ref)**2)))
        counts = [len(offsets) for offsets in spec["offsets"]]
        rows.append(dict(n=n, m=m, sampled=sampled, full_at_crossing=check, balanced=balanced,
                         full=dict(critical_mu=threshold, **first),
                         empty_sectors=counts.count(0), taps_range=[min(counts), max(counts)],
                         sector_constant_range=[float(samples[0].min()), float(samples[0].max())]))
        print(n, m, sampled["critical_mu"], threshold, first["mode"],
              flush=True)
    return reference, rows


def report(exe):
    references, rows = [], []
    for m in CHANNELS:
        ref, group = sweep(exe, m)
        references.append(ref)
        rows.extend(group)
    return dict(format="bressloff-angular-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2002", implementation_status="Dynamics angular sampling controls",
                public_claim_level="conditional numerical diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                beta=3., alpha=1., r0=.064, dc=grid.dc_integral(), max_component=SIDE//2,
                response="clipped logistic", sampled="exported Rust stencil on the common mode window",
                full="first detected crossing across the full Rust grid",
                full_at_crossing="full grid at the common-window threshold",
                balanced="restore the integrated constant multiplier in each channel",
                integral="polar integration of both wedges at each orientation count",
                fixed_subtraction="polar integral with local angular diagonal shifted by 1/m - 1/12",
                references=references, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--exe", type=Path, default=DEFAULT)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = report(args.exe)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
