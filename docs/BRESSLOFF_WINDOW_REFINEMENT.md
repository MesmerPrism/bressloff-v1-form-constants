# Figure 38 · N21 two-mode window refinement

This separate control repeats the two-slow-mode weak-shift calculation at
N21/M96 using the verified 74-update corrected field and final 1.20 N21 Schur
spectrum. It imports pure numerical helpers from the window/patch
studies and does not edit or duplicate those studies.

## Checks and bound

The field hash, LF-normalized spectrum-report hash, center shift, N21/M96
dimensions, H/S reconstruction diagnostics, high coercivity and slope range
are checked. The weak Schur spectrum must contain exactly 882 finite ordered
values. Ordinary full-H `eigsh(which='SA', k=4, v0=deterministic, ncv=48)`
provides the first two eigenvectors. Orthonormality and the direct H residual
are recorded.

The coupling matrix is explicitly `QHP` with shape `42336 x 882`, assembled in
32-column batches and retained at about 300 MB. Its Gram largest eigenvalue
gives the coupling norm. The Frobenius norm is cross-checked against the Gram
trace. The third Schur eigenvalue minus its reported error and the high bound
are transferred through the measured coupling ratio to `g`.

For native Euclidean shift radius `r`, the complement uses
`g - residual - Delta_global(r)`. The Weyl ordering condition
`max eig(U.T H U) < g-residual` is explicitly required before this transfer.
Projected analytic derivative actions use the same WIDER Gauss rule. The
cross term includes the baseline H residual, derivative action, Hessian metric
`0.2*1.5*Q^2*(1+9)`, and `0.4*exp(-50)` trim allowance. A 2x2 determinant and
principal-minor test is applied with 0.90 slack. Direct full-H eigsh controls
are replayed at zero, half-radius, and signed axis boundaries.

The N21 radius is approximately `2.226e-4`, or `0.907` of the prior N15
radius `2.453e-4`. This is a conditional finite floating-point sampled
calculation, not a computer-assisted proof. It makes no global stability,
stationarity, continuum, or calibration claim.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_window_refinement.py `
  --field Figure38-120/schur_refinement/corrected-n21-5n.npy `
  --spectrum reports/bressloff-schur-refinement.json `
  --out reports/bressloff-window-refinement.json
python -m unittest test_bressloff_window_refinement.py
```

Calibration and stability claim flags are false.
