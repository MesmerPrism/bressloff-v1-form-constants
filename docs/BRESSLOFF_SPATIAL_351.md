# Figure 38 · M96 spatial stationary refinement at N351

This bounded diagnostic continues the hash-checked M96 stationary field at
`N=315` to `N=351`, using the same WIDER parameters and unshifted scheduled
aperture. The nonlinear response is evaluated on `3N`. A separate streamed
residual is evaluated on `5N`. No spectral solve is performed.

The solver uses a six-step bounded Type-II history, slope reuse, checkpointing,
and joint spatial-inversion projection. It rejects non-finite intermediate
states and exports only a verified float64 field. The source hash is checked
against `reports/bressloff-spatial-field.json` before solving.

Reproduce from the repository root in an isolated output directory.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_spatial_351.py `
  --input Figure38-117/spatial_field/m96-315.npy `
  --work Figure38-118/spatial_351
python -m unittest discover -s tools -p 'test_bressloff_spatial_351.py'
```

The [measured field](../reports/bressloff-spatial-351.json) took 60
updates. Its fresh maximum residual was 9.80e-13 on 3N and 9.77e-13 on
5N. The periodic inversion defect was zero. Inversion maps each site
(i,j) to (−i,−j) modulo N and fixes the origin. The relative RMS
correction was 0.01389% using the lifted N315 field as denominator.
The report also gives the change relative to N351. These residuals test
the stationary equation on the retained band. They leave the field
error relative to a continuum stationary solution open.
