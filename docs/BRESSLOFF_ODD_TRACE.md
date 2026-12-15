# Bressloff odd trace

This is a bounded finite-grid diagnostic for the signed odd continuation around
the nonzero unequal seed. It is not a global branch or phase-path result.

## Reproduce

Run from the repository root with one CPU thread:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_odd_trace.py --out reports/bressloff-odd-trace.json --n 19 25 31
```

The trace uses normalized signed predictors from `-0.08` through `+0.08`,
excluding zero. The physical predictor amplitude is normalized by `N/25`, not
by `sqrt(N/25)`. The odd direction sign is fixed by the derivative of
`arg(prod(a_j))`; the phase derivative rejects zero amplitudes. Both signs are
started directly from nonzero predictors, so the singular zero-amplitude solve
is not attempted.

## Evidence from the bounded run

The report contains 24 rows: both signs at four nonzero magnitudes on each of
N=19, 25, and 31. All 24 rows converged. The largest raw residuals were:

| check | maximum |
|---|---:|
| unbordered 3N residual | 3.47e-16 |
| unbordered 5N residual | 3.75e-16 |
| independent 3N residual | 3.75e-16 |
| translation gauge residual | 5.96e-17 |

`matched_comparisons` reports phase, gain, maximum amplitude magnitude,
translation, and all three residual ranges for each sign and normalized
amplitude across the three grids. `failed_cases` is an explicit list; it is
empty for this run. A failed Newton or GMRES case must remain a failed case,
not be interpreted as branch absence. GMRES is bounded to eight restarted
cycles of length 60 and each accepted step is checked with an independent
linear residual.

## What the trace establishes

The residuals support local stationary states on the tested grids.
The [finite-amplitude continuation](BRESSLOFF_ODD_ARC.md) follows these
states farther. The [phase calculation](BRESSLOFF_PHASE_PATH.md) checks
the gain independently at a common invariant phase. Neither calculation
establishes a global connection or a continuum limit.
