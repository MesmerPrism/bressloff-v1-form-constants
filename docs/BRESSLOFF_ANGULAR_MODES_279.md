# Figure 38 · N=279, M=120 angular modes

This driver computes the 1.19 continuation of the Figure 38 angular-mode
diagnostic. It consumes the generated `m120-279.npy` field only after the
adjacent `result.json` has a matching `output_sha256`. The first mode is warm
started from the verified N=279, M=96 polished vector. The D-deflated neighbor
is warm started from the verified `neighbor-279-tight.npy` vector. The tracked
verification reports are `reports/bressloff-angular-polish.json` and
`reports/bressloff-neighbor-budget.json`.

The calculation uses N=279, M=120, P=837, GL order 2617, the existing weak
shift and Q/MU/BIAS constants, `ncv=12`, tolerance `2e-12`, and a 3900-second
bound for each solve. The original and D-projected residuals are checked for the
neighbor. Both modes also pass independent checks of the original
operator in physical space and in the retained response-slope metric.
Every required residual must be below 1e-11.

The driver compares each accepted M=120 rate with its M=96 counterpart using
the finer rate denominator and carries `input_sha256` plus each eigenpair’s
`vector_sha256` into the sidecars and aggregate report. The [cross-resolution comparison](BRESSLOFF_CROSS_BUDGET.md)
adds integration error estimates. This test covers two modes at one shift.

## Reproduction

Run from the repository root after the Figure38-119 field sidecar is complete.
The inputs below are relative paths. Use a fresh directory for new vectors.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_angular_modes_279.py `
  --field Figure38-119/angular_279/m120-279.npy `
  --field-result Figure38-119/angular_279/result.json `
  --warm Figure38-116/angular_polish/tight-279.npy `
  --out-dir replay/angular_modes_279 `
  --report replay/angular-modes-279.json `
  --old-report reports/bressloff-angular-polish.json `
  --neighbor-warm Figure38-117/neighbor_budget/neighbor-279-tight.npy `
  --neighbor-report reports/bressloff-neighbor-budget.json `
  --max-seconds 3900
python -m unittest discover -s tools -p 'test_bressloff_angular_modes_279.py'
```

The completed run retains `first-279.npy`, `neighbor-279.npy`, their individual
JSON sidecars, and the aggregate report.

## Completed diagnostic

Both modes converged with negative shifted rates and SHA-256-verified vectors.
The first mode has shifted rate `-3.879121155403453e-7`. Its eigen, physical,
and metric residuals are `3.4800e-12`, `3.4800e-12`, and `3.3222e-12`.
The D-deflated neighbor has shifted rate `-2.130019845392184e-6`. Its
projected, original unprojected, physical, and metric residuals are all below
`2.85e-12`. The sampled M96-to-M120 comparisons are classified `below` the
0.1% threshold for both modes. These are finite-grid diagnostics only. No
continuum, stability, calibration, or mode-transfer claim follows.
