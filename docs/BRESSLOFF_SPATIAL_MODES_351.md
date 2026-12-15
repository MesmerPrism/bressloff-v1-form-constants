# Bressloff N351 spatial modes

This report refines the verified N315 first mode and its neighboring mode on
the independently generated `M=96` N351 field. The solver is a bounded,
single-thread Krylov diagnostic. It uses centered Fourier zero-padding from
the verified N315 vectors, `ncv=12`, `k=1`, `tol=2e-12`, and a 3600-second
per-solve timeout. The neighbor solve removes the retained first mode with
the real response-slope (`D`) inner product.

The operator and independent physical check use 3308 aperture nodes.
The generated field metadata must include the completed 5N diagnostic.
The neighbor must pass the original and projected residual checks and
both modes must pass the independent physical and metric checks at 1e-11.

## Reproduce

Run from the repository root with one CPU thread.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python tools/bressloff_spatial_modes_351.py --first `
  --input Figure38-118/spatial_351/m96-351.npy `
  --warm Figure38-117/spatial_pair/first-315.npy `
  --out Figure38-118/spatial_modes_351/first-351.npy `
  --report Figure38-118/spatial_modes_351/first-351.json `
  --max-seconds 3600
python tools/bressloff_spatial_modes_351.py --neighbor `
  --input Figure38-118/spatial_351/m96-351.npy `
  --saved Figure38-118/spatial_modes_351/first-351.npy `
  --warm Figure38-117/spatial_pair/neighbor-315.npy `
  --out Figure38-118/spatial_modes_351/neighbor-351.npy `
  --report Figure38-118/spatial_modes_351/neighbor-351.json `
  --max-seconds 3600
python tools/bressloff_spatial_modes_351.py --assemble `
  Figure38-118/spatial_modes_351 --report reports/bressloff-spatial-modes-351.json
```

The first mode is retained if the neighbor is infeasible. The final report
compares both modes with N315 using `bressloff_rate_budget.differences`, with
the finer-grid value as the denominator, and compares the first-mode
continuous transfer from `mode_transfer.assess` with the N315 spatial-pair
`continuous_integrals.transferred_radius`.

## Evidence and limits

The field must be accompanied by `spatial_351/result.json` containing its
matching `output_sha256`. Both N315 warm vectors are checked against the
verified N315 report. The [measured overlaps](../reports/bressloff-spatial-modes-351.json)
with their N351 counterparts exceed 0.9998. The first rate changes by
0.08476% and its neighbor by 0.10976%. The original and projected residuals
for the neighbor are both below 3.36e-12. The
[combined error estimates](BRESSLOFF_REFINEMENT_BUDGET.md) include integration
for both modes. Spectral ordering and continuum stability remain open.

```powershell
python -m unittest discover -s tools -p test_bressloff_spatial_modes_351.py
```
