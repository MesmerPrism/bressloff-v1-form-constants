# Figure 38 · M96 spatial stationary refinement at N387

This bounded diagnostic continues the hash-checked M96 stationary field at
`N=351` to `N=387`, using the same WIDER parameters and unshifted scheduled
aperture. The nonlinear response is evaluated on `3N`. A separate streamed
residual is evaluated on `5N`. No spectral solve is performed.

The solver uses a six-step bounded Type-II history, slope reuse, checkpointing,
and joint spatial-inversion projection. It rejects non-finite intermediate
states and exports only a verified float64 field. The source hash is checked
against `reports/bressloff-spatial-351.json` before solving.

Reproduce from the repository root in an isolated output directory.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_spatial_387.py `
  --input Figure38-118/spatial_351/m96-351.npy `
  --work Figure38-119/spatial_387
python -m unittest discover -s tools -p 'test_bressloff_spatial_387.py'
```

The generated field took 59 accepted updates. Its fresh maximum residual was
7.462641615774146e-13 on 3N and the independently streamed 5N diagnostic was
7.450984274015582e-13. The periodic inversion defect was zero. The relative
L2 correction from the lifted N351 warm start was 0.0108449116094796%.
Inversion maps each site (i,j) to (−i,−j) modulo N and fixes the origin.
These residuals test the stationary equation on the retained band. They leave
the field error relative to a continuum stationary solution open, and
`calibration_claim_allowed` is false.
