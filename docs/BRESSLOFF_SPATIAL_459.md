# Figure 38 · M96 spatial stationary refinement at N459

This bounded diagnostic refines the verified unshifted real N423 M96 stationary
field to N459 at fixed M96, using the same WIDER parameters and the real
continuum aperture schedule `schedule(Q, 459)` with 4349 nodes. The N423 field
is interpolated as the warm start. Nonlinear response is evaluated on 3N and
an independent streamed 5N residual is evaluated after convergence. No mode,
stability, or eigenvalue solve is performed.

After 66 correction steps, the relative L2 distance from the interpolated
N423 field is 0.007004%. The maximum residual is 9.15823 × 10⁻¹³ at 3N
and 9.16156 × 10⁻¹³ at 5N. These residuals measure the accuracy of the
stationary solve on this grid.

The solver reuses the verified spatial-423 numerical primitives through an
isolated configured import. It checks the N423 source hash and prior report
parameters, guards the N459 grid and schedule, checks PAUSE before launch and
each correction, and writes source-bound atomic checkpoints. Only a verified
float64 field is exported.

Reproduce from the repository root with the generated input mounted at the
relative path shown below:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_spatial_459.py `
  --input Figure38-120/spatial_423/m96-423.npy `
  --work Figure38-122/spatial_459
python -m unittest discover -s tools -p 'test_bressloff_spatial_459.py'
```

The output is a finite-grid stationary numerical diagnostic only.
`calibration_claim_allowed` and `stability_claim_allowed` are false; no claim
about a continuum solution, source-figure calibration, or eigenmodes is made.
