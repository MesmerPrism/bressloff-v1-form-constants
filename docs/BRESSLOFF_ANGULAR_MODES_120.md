# Figure 38 · M=120 angular modes at N=243

This diagnostic refines the accepted weak-Bloch angular calculation from M=96
to M=120 on the independently generated N=243 field. The field is accepted
only when its adjacent `result.json` contains a matching `output_sha256`.
The solver uses real centered Fourier vectors, the 3N response grid, GL order
2273, the existing weak-Bloch shift, `ncv=12`, tolerance `2e-12`, and a
2700-second bound per solve. The warm seed is the pinned M=96 vector interpolated with
`scipy.signal.resample` along axis 2 and normalized.

The Toeplitz application reuses the established `sectors.Field` symbol and
the existing WIDER helpers. Verification uses a local M=120
streamed Jacobian evaluates the response slope and connectivity with spatial
FFT axes `(0, 1)`, then reports both the physical residual and the positive
response-slope metric residual. A row is written only when both residuals and
the Krylov residual are below `1e-11`. Otherwise the run is recorded as
unresolved and no vector is accepted.

## Reproduction

From the repository root, with the generated Figure38-118 and Figure38-116
directories available as relative inputs.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_angular_modes_120.py `
  --field Figure38-118/angular_120/m120-243.npy `
  --field-result Figure38-118/angular_120/result.json `
  --warm Figure38-116/angular_polish/tight-243.npy `
  --out-dir Figure38-118/angular_modes_120 `
  --report replay/angular-modes-120.json `
  --old-report Figure38-116/angular_polish/polish-243.json `
  --neighbor-warm Figure38-118/neighbor_243/neighbor-243-tight.npy `
  --neighbor-report reports/bressloff-neighbor-243.json `
  --max-seconds 2700
python -m unittest discover -s tools -p 'test_bressloff_angular_modes_120.py'
```

The report embeds the complete `first-120.json` and `neighbor-120.json`
sidecar documents under its `first` and `neighbor` keys. Each accepted
sidecar carries the shifted rate, vector SHA-256, and independent physical
and slope-metric checks. The report compares each new rate with its M=96
counterpart using
`bressloff_rate_budget.differences(old_rate, new_rate,
old_metric_residual, new_metric_residual)`, with the finer rate as the
denominator. `first-120.npy` and its sidecar are retained only for an accepted
first mode. A second, D-metric-deflated neighbor is attempted only after the
first mode passes and the independent warm neighbor is available; a failed
neighbor does not remove a verified first mode.

## Evidence and limits

The [two M120 rates](../reports/bressloff-angular-modes-120.json) are
−3.88473635e-7 and −2.13395565e-6. The sampled residual intervals put
both M96 to M120 changes below 0.1%. See the [integration error study](BRESSLOFF_REFINEMENT_BUDGET.md)
for the effect of replacing sampled integrals. These two modes at one
shift leave the rest of the spectrum open.
