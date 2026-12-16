# Figure 38 · Angular refinement at the hexagon junction

On the 25-site grid we checked the gain where two independent changes
in the relative wave amplitudes of an equal hexagon change from decay
to growth. We used 48 orientations, then 72 orientations with either
a newly computed onset and wavenumber or the original 48-orientation
values. In all three cases both rates were negative at excess gain
0.00070971908276 and positive at 0.00070973908276. Their absolute
magnitudes were between 4.39 and 4.44 × 10⁻¹⁰ at the bracket ends.

We also checked the unequal patterns on both sides. Starting from the
[measured N25 fields](BRESSLOFF_HEXAGON_JUNCTION.md) at X/Y = 0.9975
and 1.0025, we resampled only the orientation axis. Each correction
held its amplitude ratio fixed while allowing gain to vary. All six
states have positive wave product, with absolute amplitudes between
0.01 and 0.015. One shape rate is positive and the other negative
at each unequal state.

The stationary residual checks use 3N and independently evaluated
5N response grids. The 5N Jacobian also acts on the two eigenvectors
obtained at 3N. Inversion uses the periodic reflection about the
physical origin, equivalent to reversing both centered Fourier indices
without conjugation. This finite, one-cell comparison leaves the global
connection to the roll family and continuum stability open.

## Reproduction

Run at the repository root with the generated data directory alongside
`tools` and `reports`.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_junction_angular.py `
  --source reports/bressloff-hexagon-junction.json `
  --data-root Figure38-122/hexagon_junction `
  --work Figure38-122/junction_angular `
  --out reports/bressloff-junction-angular.json
```
