# Bressloff N387 spatial modes

At N387 and M96, both rates are negative. The first is −3.86901082 × 10⁻⁷
and the neighboring rate is −2.12284118 × 10⁻⁶. Independent residuals are
below 3.66 × 10⁻¹² and 1.28 × 10⁻¹² respectively. The neighbor also
passes the check against the original operator after deflation.
See the [report](../reports/bressloff-spatial-modes-387.json) for the
rates and the [comparison](BRESSLOFF_CROSS_BUDGET.md) for integration error.

We reused the N351 Krylov and D-deflation code. The N387
quadrature schedule is `schedule(Q, 387)`, with 3654 aperture nodes, `k=1`,
`ncv=12`, `tol=2e-12`, and a 5400-second bound per solve. The first mode is
solved first, followed by the D-deflated neighbor.

The field input is `Figure38-119/spatial_387/m96-387.npy`. It must be finite
float64 `(387, 387, 96)`. Its adjacent `result.json` must report
`stationary_solve_performed=true`, matching `output_sha256`, `n=387`, `m=96`,
`p=1161`, `fine_diagnostic_p=1935`, the 3654-node GL schedule, and fresh
`fresh_map_validation.max` and `fine_residual_diagnostic.max` values at or
below `1e-12`.
Warm starts are the verified
`Figure38-118/spatial_modes_351/first-351.npy` and `neighbor-351.npy`, checked
against the vector hashes in `reports/bressloff-spatial-modes-351.json`.

Each individual report has the 1.18 `first`/`neighbor` eigenpair schema with
`input.sha256`, `warm_start.sha256`, and `eigenpair.vector_sha256`. Outputs are
written only after independent physical and response-slope-metric residuals
are below `1e-11`. The neighbor additionally requires both original and
projected residuals below that threshold. The aggregate report compares the
351-to-387 sampled rates using the finer rate magnitude as denominator.

## Replay

Run from the repository root using a working copy of the restart data.
The commands below write new vectors and sidecars in that copy.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$figure38Root = "."
python tools/bressloff_spatial_modes_387.py --first `
  --input (Join-Path $figure38Root "Figure38-119/spatial_387/m96-387.npy") `
  --warm (Join-Path $figure38Root "Figure38-118/spatial_modes_351/first-351.npy") `
  --out (Join-Path $figure38Root "Figure38-119/spatial_modes_387/first-387.npy") `
  --report (Join-Path $figure38Root "Figure38-119/spatial_modes_387/first-387.json") `
  --max-seconds 5400
python tools/bressloff_spatial_modes_387.py --neighbor `
  --input (Join-Path $figure38Root "Figure38-119/spatial_387/m96-387.npy") `
  --saved (Join-Path $figure38Root "Figure38-119/spatial_modes_387/first-387.npy") `
  --warm (Join-Path $figure38Root "Figure38-118/spatial_modes_351/neighbor-351.npy") `
  --out (Join-Path $figure38Root "Figure38-119/spatial_modes_387/neighbor-387.npy") `
  --report (Join-Path $figure38Root "Figure38-119/spatial_modes_387/neighbor-387.json") `
  --max-seconds 5400
python tools/bressloff_spatial_modes_387.py --assemble `
  (Join-Path $figure38Root "Figure38-119/spatial_modes_387") `
  --report replay-spatial-modes-387.json
```

These two modes at one shift leave the rest of the spectrum and the
continuum limit open.
