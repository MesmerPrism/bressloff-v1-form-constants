# How lateral aperture changes the leading orientation mode

`tools/bressloff_aperture.py` measures the lateral aperture half-widths
`0, 5, 15, 30, 45, 60, 90` degrees in the finite orientation model.  The
tracked output is [bressloff-aperture.json](../reports/bressloff-aperture.json).

## Method

The angular local operator is taken exactly from
`bressloff_emergence.local(m, "finite")`.  At each half-width, a symmetric
Gauss-Legendre integral supplies the lateral diagonal.  Reflection-even and
reflection-odd blocks are formed explicitly; neither branch is assumed to be
the leading mode.  A 121-point coarse q scan brackets every local maximum,
followed by bounded scalar refinement.  Results are reported for 24 and 48
orientations, with the 48-orientation result used for the summary prediction.

The eigenvectors are orientation samples. We multiply the unit Euclidean
vectors by √m for unit RMS and rotate the samples by whole grid shifts
for 120° and 90°. A pure cosine gives a self moment of 1.5 and a zero
hexagonal gap. At 60° the measured gap is −0.0287210, in agreement with
the [full roll calculation](BRESSLOFF_EXCHANGE.md) at zero bias.

The report contains the critical q and gain (`1 / eigenvalue`), normalized
eigenfunction, cosine/sine parity branch, parity alignment, cubic gaps
`2 gamma_hex - gamma0`, triad coefficient, square gap, and a degeneracy guard.
At 60 degrees the generated matrix is checked against the native emergence
symbol; the recorded maximum absolute difference is `1.11e-16`.

## Measured result

At 0, 5, 15, and 30 degrees the odd branch leads the scanned range, so
the script makes no even-contoured roll/hexagon inference.  The leading branch
is even at 45 and 60 degrees.  Its cubic gap is negative in both cases, which
is the measured near-onset diagnostic for hexagon-favouring competition in this
normal-form convention.  The 90-degree row is explicitly marked angularly
degenerate and has no selection prediction. The [nonlinear trajectories](BRESSLOFF_APERTURE_RUNS.md)
test finite-time competition separately. Small bounded amplitude residual
checks are included only for non-degenerate even rows; they are algebraic
near-onset checks, not nonlinear PDE stability calculations.

Solving for equal heights of the two maxima in the 30°–45° bracket gives
**44.57864°** at both resolutions, with critical gain 0.907708. The
corresponding q values differ, 0.97073 even and 0.98470 odd. This is a
change in which wave reaches onset first. At 90° the two peaks instead
coincide at the same q. The search covers 0.05 ≤ q ≤ 3.

These are conditional diagnostics of the finite model.  They do not establish
a global stability result, persistence away from onset, or a claim about all
possible spatial modes.  Crossings, weak parity alignment, and the 90-degree
angular degeneracy are guarded in the report rather than resolved by an
arbitrary branch choice.

## Reproduction

From the repository root, with the existing project Python environment:

```powershell
python tools/bressloff_aperture.py --out "$env:TEMP/bressloff-aperture.json"
Get-FileHash "$env:TEMP/bressloff-aperture.json",reports/bressloff-aperture.json
python -m unittest discover -s tools -p test_bressloff_aperture.py
```

The script caches aperture quadrature nodes and spectral
evaluations during a run, and writes deterministic JSON with no private-source
inputs.
