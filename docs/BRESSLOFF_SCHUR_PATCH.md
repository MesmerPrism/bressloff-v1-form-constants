# Figure 38 · Coupled weak-shift Schur patch

This control extends the isolated zero/weak-shift checks with a
conditional nonzero neighborhood around the confirmed weak Bloch shift for the
sampled N15/M96 finite-band form. It imports `bressloff_schur_spectrum` only
for its read-only `FourierOperator`, `high_bound`, and field validation logic.
it does not rerun correction or Schur-column production solves.

## Method

The WIDER diagonal multiplier is evaluated with the same Gauss-Legendre rule
used by `make_diagonal`. Its shift derivative is computed analytically at the
base shift. A uniform second-derivative envelope gives

`||D(s)-D(s0)|| <= L0*r + L1*r^2 + 0.4*exp(-50)`,

where `r = ||s-s0||_2` in the two native WIDER shift coordinates. The
continuous untrimmed envelope is `L1 = 0.2*1.5*Q^2*(1+9)`, from the native
shift Jacobian norm squared and `|d^2 exp(-a*u^2/2)/du^2| <= a`. The final
term is the explicit two-endpoint allowance for the implemented `|u|>10`
quadrature skip. Since
`H = S - MU*S*D*S`, the sampled perturbation is bounded by
`MU*slope_max^2*(L0*r + L1*r^2 + 0.4*exp(-50))`.

The full-form transfer uses the block congruence

`H = L* diag(Schur, C_HH) L`,

with `||L^-1|| <= 1 + ||C_HH^-1 B*||`. The report explicitly builds
`B=QHP` with shape `21600 x 450`, obtains its spectral norm from the largest
eigenvalue of `B.T@B`, and cross-checks `trace(B.T@B)` against `||B||_F^2`.
Only a relative floating-point margin is added. No power-iteration safety
factor is used. The 1.20 weak Schur minimum is reduced
by its reported solve error and `1e-12` margin.

## Reproduce

From the repository root with NumPy and SciPy available:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_schur_patch.py `
  --field Figure38-120/schur_spectrum/corrected-n15-5n.npy `
  --out reports/bressloff-schur-patch.json
python -m unittest discover -s tools -p test_bressloff_schur_patch.py
```

The input is hash-guarded to the confirmed generated 1.20 N15/M96 5N field.
The callable analysis rejects wrong shapes, non-real/nonfinite fields, wrong
shift vectors, and non-inversion-even arrays.

The generated control reports a Euclidean radius of approximately
`1.35e-6` and a conditional full-form lower margin of approximately
`1.26e-7`. Independent centered full-grid derivative probes and exact diagonal
perturbations at six boundary directions are below
the Lipschitz bound, and direct high-block controls remain positive.

These are finite sampled-form diagnostics conditional on the cited 1.20
Schur report and explicit finite-matrix coupling calculation. They do not establish global
stability, stationarity, or continuum coverage. Calibration and stability
claim flags are false.
