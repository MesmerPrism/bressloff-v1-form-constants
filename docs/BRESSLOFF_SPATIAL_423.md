# Figure 38 · M96 spatial stationary refinement at N423

This bounded diagnostic refines the verified real N387 M96 stationary field to
N423 at fixed M96, using the same WIDER parameters and the real continuum
aperture schedule `schedule(Q, 423)`. The N387 field is interpolated as the
warm start. Nonlinear response is evaluated on 3N and an independent streamed
5N residual is evaluated after convergence.

After 59 updates the fresh 3N and 5N maximum residuals were 8.04 × 10⁻¹³
and 8.02 × 10⁻¹³. Spatial inversion gave the same field exactly. The
relative L² difference from the interpolated N387 field was 0.00864%,
normalized by the corrected N423 norm. The [paired modes](BRESSLOFF_SPATIAL_MODES_423.md)
use this field without shifting the equilibrium itself.

The solver uses the spatial-387 bounded Type-II history, slope reuse,
checkpointing, and joint spatial-inversion projection. It rejects non-finite
states and exports only a verified float64 field. The N387 input hash and its
reported WIDER parameters are checked before solving.

Reproduce from the repository root with the generated input at the
relative path below. Use an empty output directory for a fresh run.
Checkpoints store the source hash and the current iterate. Resumption
rebuilds the acceleration history, so the sequence of iterates can differ.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_spatial_423.py `
  --input Figure38-119/spatial_387/m96-387.npy `
  --work replay/spatial_423
python -m unittest discover -s tools -p 'test_bressloff_spatial_423.py'
```

The [report](../reports/bressloff-spatial-423.json) records the stationary
field check on this finite grid. A small residual does not bound the
distance to a continuum solution.
