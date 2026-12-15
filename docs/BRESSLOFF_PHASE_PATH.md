# Bressloff invariant triad phase path

This is a bounded local diagnostic for the negative-product odd-switch seed.
It uses the translation-invariant complex triad product
`arg(A1 A2 A3)`, not raw wave amplitudes, as the continuation coordinate.
The stationary corrector solves the full field equation with a square bordered
GMRES system: field, gain, and two normalized translation columns, with three
exact normalized phase conditions. It records checked linear residuals,
unbordered 3N and 5N residuals, an independent 3N residual, amplitude collapse,
and the phase/translation rank monitor. The earlier LSMR result is historical
context only.

## Reproduce

From the repository root, with one CPU thread:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_phase_path.py --work "$env:TEMP/bressloff-phase-path" --out reports/bressloff-phase-path.json
python -m unittest tools/test_bressloff_phase_path.py
```

Use a separate temporary `--work` directory for each replay.

## First-pass evidence

The conjugated and Fourier-aligned N19 seed is stationary to approximately
`1.10e-14` in both 3N and 5N residuals, with minimum complex-wave amplitude
`0.01146`. The GMRES route reaches phase `-1.939118`, matching the independent
odd-arc state at normalized amplitude 3, with gain excess `0.0025829284`, minimum amplitude `0.01572`,
and 3N/5N residuals at approximately `5e-16`. It also reaches `-1.8`.

The next target, `-1.5`, is unresolved: the final residual is about `1.1e-6`
while the phase/translation rank monitor remains positive at about `0.089`.
This is a numerical continuation boundary, not evidence that the branch ends
or that an amplitude vanishes.

The independently reconstructed N25 trace uses the identical N19 phase
schedule and records its same-phase row at `-1.939118` for direct comparison.
The report also compares that row and the N19 row with the saved odd-arc row at
the same phase, including complex amplitudes and gain. Thus no phase-zero
endpoint or equal-gain junction is claimed. The report’s connection comparison is a gain-only check against the existing
`bressloff-connection.json` hexagon junction; it is explicitly not an
independent equal-gain field match.

The report metadata sets `calibration_claim_allowed=false` and limits the
result to a finite-grid diagnostic. Failed correctors are retained as
unresolved rows and are not treated as branch exclusion.

## Next discriminating step

Continue the square bordered GMRES corrector with adaptive phase steps no larger
than `0.005` radians near the unresolved `-1.5` target, tightening steps near
rank loss. At each accepted phase, solve N19 and N25 independently at the same
unwrapped target phase and compare gain, complex amplitudes after translation
alignment, 3N/5N residuals, and minimum amplitude. If a candidate reaches phase
zero, reproduce it at the CONNECTION junction gain and compare the full field at
equal gain; only that independent comparison can support a junction claim.
